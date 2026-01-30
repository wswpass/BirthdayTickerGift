# trader.py
import time
import datetime
import numpy as np
from multiprocessing import Process, Queue, Event, shared_memory
from dataclasses import dataclass
from typing import List, Dict, Optional, Set
import queue
from message import send_webhook_msg
from logger import logger

# 从 config 引入板块概念表
try:
    from config import STOCK_PAGES
except ImportError:
    # 为了防止没有 config.py 导致报错，这里给一个默认空字典
    print("[Trader] Warning: config.py not found or STOCK_PAGES missing.")
    STOCK_PAGES = {}

# 从 state.py 引入必要的类型定义，用于在子进程中重建 numpy 视图
from state import STOCK_DTYPE, SPEED_DTYPE, AppState

# ===========================
# 策略配置
# ===========================
CONFIG = {
    "HARD_STOP_LOSS": -3.0,      # 硬止损：亏损3%
    "BREAK_EVEN_TRIGGER": 1.5,   # 触发保本：涨幅超过1.5%
    "BREAK_EVEN_LEVEL": 0.2,     # 保本线：锁定0.2%
    "TRAILING_GAP": 1.5,         # 回撤止盈：回撤1.5%
    "MOMENTUM_EXIT_THRESHOLD": 2.0, # 动能门槛：涨幅>2%
    "MOMENTUM_PANIC_SPEED": -0.4,   # 动能急跌：涨速<-0.4%
    "TIME_FORCE_EXIT": "14:50",  # 尾盘清仓
    "LOOP_INTERVAL": 10,          # 轮询间隔(秒)
    
    # --- 新增配置 ---
    "SPEED_WARN_THRESHOLD": 0.5, # 快速涨速提醒阈值：3% (分钟涨速)
    "SPEED_WARN_COOLDOWN": 30,   # 提醒冷却时间(秒)，防止同一只股票连续刷屏
}

@dataclass
class Holding:
    code: str
    name: str
    cost_price: float
    buy_date: str
    max_price_seen: float = 0.0
    max_pct_seen: float = -10.0
    status: str = "HOLDING"

@dataclass
class TradeSignal:
    code: str
    name: str
    price: float
    profit_pct: float
    reason: str
    timestamp: str


def trader_worker_process(
    shm_name_snapshot: str, shape_snapshot: tuple,
    shm_name_speed: str, shape_speed: tuple,
    code_map: Dict[str, int],
    holdings_data: List[Dict],
    signal_queue: Queue,
    stop_event: Event
):
    """
    独立进程：连接共享内存 -> 监控持仓 & 市场异动 -> 发送信号
    """
    pid = time.process_time()
    
    # 1. 连接快照共享内存
    try:
        existing_shm_snap = shared_memory.SharedMemory(name=shm_name_snapshot)
        stocks_array = np.ndarray(shape_snapshot, dtype=STOCK_DTYPE, buffer=existing_shm_snap.buf)
    except Exception as e:
        print(f"[Trader Process] 连接快照内存失败: {e}")
        return

    # 2. 连接涨速共享内存
    try:
        existing_shm_speed = shared_memory.SharedMemory(name=shm_name_speed)
        speeds_array = np.ndarray(shape_speed, dtype=SPEED_DTYPE, buffer=existing_shm_speed.buf)
    except Exception as e:
        print(f"[Trader Process] 连接涨速内存失败: {e}")
        existing_shm_snap.close()
        return

    # 3. 初始化持仓对象
    holdings_map = {}
    for h in holdings_data:
        obj = Holding(
            code=h['code'],
            name=h['name'],
            cost_price=h['cost'],
            buy_date=h.get('date', 'Unknown'),
            status='HOLDING'
        )
        obj.max_price_seen = h['cost']
        holdings_map[h['code']] = obj

    # 4. [新增] 预处理 STOCK_PAGES，构建 监控列表 和 概念映射
    #    目标：快速根据 code 找到 idx 和 概念名称
    #    结构: monitor_list = [ (idx, code, name, "概念A,概念B") ... ]
    concept_map: Dict[str, List[str]] = {} # code -> [concept1, concept2]
    
    for concept, stocks_dict in STOCK_PAGES.items():
        for name, code in stocks_dict.items():
            code = str(code).strip()
            if code not in concept_map:
                concept_map[code] = []
            concept_map[code].append(concept)
            
    # 构建高效的遍历列表，只监控存在于 shared_memory (code_map) 中的股票
    speed_monitor_targets = []
    for code, concepts in concept_map.items():
        idx = code_map.get(code)
        if idx is not None and idx < shape_snapshot[0]:
            # 获取股票名称（优先用 STOCK_PAGES 里的，如果没有则暂空，实际运行中从内存读可能更准）
            # 这里我们只存 idx 和 concept_str
            concept_str = "/".join(concepts) # 这里的概念可能是 "算力/芯片"，用于后续分组
            speed_monitor_targets.append({
                'idx': idx,
                'code': code,
                'concepts': concept_str
            })
    
    # 记录上一次报警时间，用于冷却： {code: timestamp}
    last_speed_warning_time = {}

    print(f"[Trader Process] 启动成功")
    print(f" -> 监控持仓: {len(holdings_map)} 个")
    print(f" -> 监控异动: {len(speed_monitor_targets)} 个 (来自 {len(STOCK_PAGES)} 个板块)")

    try:
        while not stop_event.is_set():
            now = datetime.datetime.now()
            current_time_str = now.strftime("%H:%M:%S")
            ts_now = time.time()
            
            # --- 消息收集器 ---
            sell_messages = []
            
            # 这里的 speed_alerts 存放字典: {'concept': 'xx', 'code': 'xx', 'name': 'xx', 'speed': 1.2, 'pct': 3.4}
            speed_alerts = [] 

            # ===========================
            # Part A: 持仓卖出监控
            # ===========================
            active_holdings = [h for h in holdings_map.values() if h.status == "HOLDING"]
            
            for holding in active_holdings:
                idx = code_map.get(holding.code)
                
                # 安全检查
                if idx is None or idx >= shape_snapshot[0]:
                    continue

                row = stocks_array[idx]
                
                if row['当前价'] == 0: continue

                current_price = row['当前价']
                profit_pct = (current_price - holding.cost_price) / holding.cost_price * 100
                current_speed = speeds_array[idx]['speed']

                # 更新最高价
                if current_price > holding.max_price_seen:
                    holding.max_price_seen = current_price
                    holding.max_pct_seen = profit_pct

                # --- 策略核心逻辑 ---
                sell_signal = False
                sell_reason = ""

                # 1. 硬止损
                if profit_pct <= CONFIG["HARD_STOP_LOSS"]:
                    sell_signal = True
                    sell_reason = f"🛑 **硬止损** (当前 {profit_pct:.2f}%)"

                # 2. 保本离场
                elif holding.max_pct_seen >= CONFIG["BREAK_EVEN_TRIGGER"] and profit_pct <= CONFIG["BREAK_EVEN_LEVEL"]:
                    sell_signal = True
                    sell_reason = f"🛡️ **保本离场** (最高 {holding.max_pct_seen:.2f}%)"

                # 3. 回撤止盈
                elif holding.max_pct_seen > CONFIG["BREAK_EVEN_TRIGGER"]:
                    drawdown = holding.max_pct_seen - profit_pct
                    if drawdown >= CONFIG["TRAILING_GAP"]:
                        sell_signal = True
                        sell_reason = f"💰 **回撤止盈** (回撤 {drawdown:.2f}%)"

                # 4. 动能急跌
                elif profit_pct > CONFIG["MOMENTUM_EXIT_THRESHOLD"] and current_speed <= CONFIG["MOMENTUM_PANIC_SPEED"]:
                    sell_signal = True
                    sell_reason = f"📉 **动能衰竭** (涨速 {current_speed:.2f}%)"

                # 5. 尾盘清仓 (注意：比较时间字符串需要格式对齐，这里简化处理)
                elif current_time_str[:5] >= CONFIG["TIME_FORCE_EXIT"]:
                    sell_signal = True
                    sell_reason = f"⏰ **尾盘清仓**"

                # --- 触发信号 ---
                if sell_signal:
                    holding.status = "SOLD"
                    # 格式化卖出消息
                    msg_line = f"- **{holding.name}** (`{holding.code}`): {sell_reason}\n  - 卖出价: {current_price:.2f} | 盈亏: {profit_pct:.2f}%"
                    sell_messages.append(msg_line)

            # ===========================
            # Part B: 快速涨速监控 (STOCK_PAGES)
            # ===========================
            for target in speed_monitor_targets:
                idx = target['idx']
                code = target['code']
                
                # 读取涨速
                speed_val = speeds_array[idx]['speed']
                
                # 检查阈值
                if speed_val >= CONFIG["SPEED_WARN_THRESHOLD"]:
                    # 检查冷却时间
                    last_time = last_speed_warning_time.get(code, 0)
                    if ts_now - last_time > CONFIG["SPEED_WARN_COOLDOWN"]:
                        # 触发提醒，先收集数据，不直接生成字符串
                        row = stocks_array[idx] # 读取名称等快照信息
                        try:
                            # 处理 byte string 转 string (numpy 中是 bytes)
                            if isinstance(row[1], bytes):
                                name_decoded = row[1].decode('utf-8', 'ignore').strip()
                            else:
                                name_decoded = str(row[1])
                        except:
                            name_decoded = "未知名称"
                            
                        pct_change = row['涨跌幅'] 
                        
                        speed_alerts.append({
                            'code': code,
                            'name': name_decoded,
                            'speed': speed_val,
                            'pct': pct_change,
                            'concept_group': target['concepts'] # 用于分组
                        })
                        
                        # 更新冷却时间
                        last_speed_warning_time[code] = ts_now

            # ===========================
            # Part C: 发送聚合消息
            # ===========================
            if sell_messages or speed_alerts:
                full_msg_lines = []
                full_msg_lines.append(f"## 🔔 策略监控通知 `{current_time_str}`")
                
                # 1. 处理卖出信号
                if sell_messages:
                    full_msg_lines.append("\n### 🔴 卖出信号")
                    full_msg_lines.extend(sell_messages)
                
                # 2. 处理异动提醒（按板块分组并优化格式）
                if speed_alerts:
                    full_msg_lines.append("\n### ⚡ 异动提醒")
                    
                    # 按概念分组: { "算力": [item1, item2], "芯片": [item3] }
                    grouped_alerts = {}
                    for item in speed_alerts:
                        group_name = item['concept_group']
                        if group_name not in grouped_alerts:
                            grouped_alerts[group_name] = []
                        grouped_alerts[group_name].append(item)
                    
                    # 遍历分组生成消息
                    for concept_name, items in grouped_alerts.items():
                        # 板块标题
                        full_msg_lines.append(f"\n#### 📂 {concept_name}")
                        
                        for item in items:
                            # 涨速格式处理
                            s_val = item['speed']
                            s_str = f"+{s_val:.2f}%"
                            
                            # 涨速大于1则红色高亮 (使用 Emoji 和 加粗)
                            if s_val > 1.0:
                                s_display = f"🔴 **{s_str}**"
                            else:
                                s_display = f"🚀 {s_str}"
                                
                            # 组合单行: - 股票名 (代码) : 涨速 | 涨幅
                            line = f"- **{item['name']}** `{item['code']}` : {s_display} | 📈 {item['pct']:.2f}%"
                            full_msg_lines.append(line)
                
                final_markdown = "\n".join(full_msg_lines)
                
                # 发送 Webhook
                # send_webhook_msg(final_markdown)

            # 检查是否所有持仓都卖完了，如果策略要求卖完退出，可以在这里 break
            # if not [h for h in holdings_map.values() if h.status == "HOLDING"]:
            #    break
            
            time.sleep(CONFIG["LOOP_INTERVAL"])

    except Exception as e:
        logger.error(f"[Trader Process] 运行时异常: {e}")
        import traceback
        traceback.print_exc()
    finally:
        print("[Trader Process] 退出，关闭内存连接")
        existing_shm_snap.close()
        existing_shm_speed.close()

# ===========================
# 主进程管理类
# ===========================

class TraderManager:
    _instance = None
    
    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(TraderManager, cls).__new__(cls)
        return cls._instance

    def __init__(self):
        if hasattr(self, '_initialized') and self._initialized:
            return
        self._initialized = True
        
        self._process: Optional[Process] = None
        self._signal_queue = Queue()
        self._stop_event = Event()
        self.is_running = False

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls()
        return cls._instance

    def start_monitoring(self, holdings_list: List[Dict]):
        """
        在主进程中被调用。
        获取 state.py 创建的共享内存参数，并将它们传递给子进程。
        """
        if self.is_running:
            print("[TraderManager] 监控已经在运行中")
            return

        # 1. 获取 AppState 实例以访问共享内存配置
        app = AppState.get_instance()
        
        if not app._shm_snap or not app._shm_speed:
            print("[TraderManager] 错误: 数据引擎(AppState)尚未初始化，无法启动策略")
            return

        self._stop_event.clear()
        
        # 2. 启动子进程
        self._process = Process(
            target=trader_worker_process,
            args=(
                app._shm_snap.name, app._shape_snap,   # 快照内存信息
                app._shm_speed.name, app._shape_speed, # 涨速内存信息
                app.code_map,                          # 股票代码映射表
                holdings_list,                         # 待监控持仓
                self._signal_queue,                    # 信号队列
                self._stop_event                       # 停止事件
            )
        )
        self._process.daemon = True
        self._process.start()
        self.is_running = True
        print(f"[TraderManager] 监控子进程启动 (PID: {self._process.pid})")

    def stop_monitoring(self):
        """停止监控"""
        if not self.is_running or not self._process:
            return

        self._stop_event.set()
        self._process.join(timeout=2)
        
        if self._process.is_alive():
            self._process.terminate()
            
        self.is_running = False
        print("[TraderManager] 监控已停止")

    def get_new_signals(self) -> List[TradeSignal]:
        """非阻塞获取信号，供 main.py 调用"""
        signals = []
        try:
            while True:
                sig = self._signal_queue.get_nowait()
                signals.append(sig)
        except queue.Empty:
            pass
        return signals

# ===========================
# 测试用例
# ===========================
if __name__ == "__main__":
    # 模拟 Main.py 的行为
    print(">>> 启动 Data Engine...")
    app_state = AppState.get_instance()
    time.sleep(5) 

    # 准备持仓
    my_positions = [
        {'code': '600519', 'name': '贵州茅台', 'cost': 1700.00},
        {'code': 'sz000001', 'name': '平安银行', 'cost': 10.00},
    ]

    # 启动交易策略
    print(">>> 启动 Trader Strategy...")
    manager = TraderManager.get_instance()
    manager.start_monitoring(my_positions)

    try:
        print("[Main] 系统运行中... (Ctrl+C 停止)")
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("[Main] 正在停止...")
    finally:
        manager.stop_monitoring()
        app_state.cleanup()