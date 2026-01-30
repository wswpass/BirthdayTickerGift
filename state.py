# state.py
import random
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any
import config
import os
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
import requests
import re
import time
import numpy as np
from multiprocessing import Process, shared_memory, Value
import ctypes
import datetime
import math

# --- 配置常量 ---

# 指数代码列表
INDEX_CODES = [
    "s_sh000001", "s_sz399001", "s_sz399006", "s_sh000688",  # A股
    "s_r_hkHSI", "s_r_hkHSTECH", "s_usDJI", "s_usIXIC",      # 港美
    "gzFCHI", "gzGDAXI", "gzN225", "gzFTSTI", "gzTWII", "gzKS11",    # 全球
    "fqUS_GC_1", "fqUS_CL_1"                                 # 商品
]

# 指数名称映射
INDEX_NAME_MAP = {
    "s_sh000001": "上证指数", "s_sz399001": "深证成指", "s_sz399006": "创业板指",
    "s_sh000688": "科创50", "s_r_hkHSI": "恒生指数", "s_r_hkHSTECH": "恒生科技",
    "s_usDJI": "道琼斯", "s_usIXIC": "纳斯达克", "gzFCHI": "法国CAC40",
    "gzGDAXI": "德国DAX", "gzN225": "日经225", "gzFTSTI": "海峡时报",
    "gzTWII": "台湾加权", "fqUS_GC_1": "COMEX黄金", "fqUS_CL_1": "WTI原油",
    "gzKS11": "韩国综合"
}

# --- 辅助格式化函数 ---

def custom_readable(amount):
    if amount is None: return ""
    if amount >= 100000000:
        return f"{round(amount / 100000000, 2)}亿"
    elif amount >= 10000000:
        return f"{round(amount / 100000000, 2)}亿"
    else:
        return f"{round(amount / 10000, 2)}万"
    
def custom_format(price, lots):
    if price is None or lots is None: return ""
    return f"{price} {custom_readable(price * lots * 100)}"

def load_total_stock(only_config=True):
    back = None
    path = './total_stocks.json' 
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            back = json.load(f)
    else:
        pass
    
    if not back: return [[], {}, {}]

    toload = set()
    if only_config:
        for concept, page in config.STOCK_PAGES.items():
            for code in page.values():
                toload.add(code)
    else:
        toload = set([item['dm'] for item in back])
    back = list(filter(lambda x: x['dm'] in toload, back))
    temp1 = {}
    temp2 = {}
    for item in back:
        if item['dm'] not in temp1:
            temp1.update({item['jys'] + item['dm']: item['mc'].strip().replace('Ａ', 'A').replace('  ', '').replace(' ', '')})
        if item['mc'] not in temp2:
            temp2.update({item['mc']: item})
    return [back, temp1, temp2]

def filter_stocks(total_stock_list, filter_code = ()):
    filtered_list = []
    filter_code = tuple(filter_code) + ('8', )
    for stock in total_stock_list:
        stock_code = stock['dm']
        stock_name = stock['mc'].lower()
        if  stock_code.startswith(filter_code): 
            continue
        if 'st' in stock_name or '退市' in stock_name:
            continue
        filtered_list.append(stock)
    return filtered_list

# --- 爬虫相关函数 (快照数据) ---

def parse_response(response_text: str) -> Dict[str, Dict]:
    stocks_data = {}
    pattern = re.compile(r'v_(.*?)="(.*?)"')
    matches = pattern.findall(response_text)
    
    for code, data_str in matches:
        data = data_str.split('~')
        if len(data) < 50:
            continue
        try:
            pure_code = data[2] 
            stock_info = {
                "股票代码": pure_code,
                "股票名称": data[1],
                "当前价": float(data[3]) if data[3] else 0.0,
                "昨收": float(data[4]) if data[4] else 0.0,
                "今开": float(data[5]) if data[5] else 0.0,
                "成交量(手)": int(data[6]) if data[6] else 0,
                "外盘": int(data[7]) if data[7] else 0,
                "内盘": int(data[8]) if data[8] else 0,
                "卖五金额": custom_format(float(data[27]) , int(data[28])) if data[27] and data[28] else "",
                "卖四金额": custom_format(float(data[25]) , int(data[26])) if data[25] and data[26] else "",
                "卖三金额": custom_format(float(data[23]) , int(data[24])) if data[23] and data[24] else "",
                "卖二金额": custom_format(float(data[21]) , int(data[22])) if data[21] and data[22] else "",
                "卖一金额": custom_format(float(data[19]) , int(data[20])) if data[19] and data[20] else "",
                "买一金额": custom_format(float(data[9]) , int(data[10])) if data[9] and data[10] else "",
                "买二金额": custom_format(float(data[11]) , int(data[12])) if data[11] and data[12] else "",
                "买三金额": custom_format(float(data[13]) , int(data[14])) if data[13] and data[14] else "",
                "买四金额": custom_format(float(data[15]) , int(data[16])) if data[15] and data[16] else "",
                "买五金额": custom_format(float(data[17]) , int(data[18])) if data[17] and data[18] else "",
                "买一价": float(data[9]) if data[9] else 0.0,
                "买一量(手)": int(data[10]) if data[10] else 0,
                "买二价": float(data[11]) if data[11] else 0.0,
                "买二量(手)": int(data[12]) if data[12] else 0,
                "买三价": float(data[13]) if data[13] else 0.0,
                "买三量(手)": int(data[14]) if data[14] else 0,
                "买四价": float(data[15]) if data[15] else 0.0,
                "买四量(手)": int(data[16]) if data[16] else 0,
                "买五价": float(data[17]) if data[17] else 0.0,
                "买五量(手)": int(data[18]) if data[18] else 0,
                "卖一价": float(data[19]) if data[19] else 0.0,
                "卖一量(手)": int(data[20]) if data[20] else 0,
                "卖二价": float(data[21]) if data[21] else 0.0,
                "卖二量(手)": int(data[22]) if data[22] else 0,
                "卖三价": float(data[23]) if data[23] else 0.0,
                "卖三量(手)": int(data[24]) if data[24] else 0,
                "卖四价": float(data[25]) if data[25] else 0.0,
                "卖四量(手)": int(data[26]) if data[26] else 0,
                "卖五价": float(data[27]) if data[27] else 0.0,
                "卖五量(手)": int(data[28]) if data[28] else 0,
                "时间": data[30],
                "涨跌": float(data[31]) if data[31] else 0.0,
                "涨跌幅": float(data[32]) if data[32] else 0.0,
                "最高": float(data[33]) if data[33] else 0.0,
                "最低": float(data[34]) if data[34] else 0.0,
                "成交信息": data[35] if data[35] else "",
                "成交量": float(data[36]) if data[34] else 0.0,
                "成交额(万)": float(data[37]) if data[37] else 0.0,
                "换手率": float(data[38]) if data[38] else 0.0,
                "市盈率": float(data[39]) if data[39] else 0.0,
                "振幅": float(data[43]) if data[43] else 0.0,
                "流通市值(亿)": float(data[44]) if data[44] else 0.0,
                "总市值(亿)": float(data[45]) if data[45] else 0.0,
                "市净率": float(data[46]) if data[46] else 0.0,
                "委差": float(data[50]) if data[50] else 0.0,
                "委比": float(data[53]) if data[53] else 0.0,
            }
            stocks_data[pure_code] = stock_info
        except Exception as e:
            continue
    return stocks_data

def fetch_stock_data_batch(stock_codes: List[str]) -> Dict[str, Dict]:
    base_url = "https://web.sqt.gtimg.cn/utf8/q="
    codes_str = ",".join(stock_codes)
    url = f"{base_url}{codes_str}&r={random.randint(10**15, 10**16 - 1)}"
    try:
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            return parse_response(response.text)
    except:
        pass
    return {}

def batch_fetch_stock_data_multithread(total_stock_code_list: List[str], max_workers: int = 8) -> pd.DataFrame:
    all_data = []
    batch_size = 80 
    batches = [total_stock_code_list[i:i+batch_size] 
            for i in range(0, len(total_stock_code_list), batch_size)]
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(fetch_stock_data_batch, batch): batch for batch in batches}
        for future in as_completed(futures):
            try:
                batch_data = future.result()
                if batch_data:
                    all_data.extend(batch_data.values())
            except Exception:
                pass
    
    if not all_data:
        return pd.DataFrame()
    return pd.DataFrame(all_data)

# --- 爬虫相关函数 (指数数据) ---

def fetch_index_data_batch() -> List[Tuple]:
    """
    抓取指数数据并返回符合 INDEX_DTYPE 的元组列表。
    """
    data_list = []
    try:
        url = f"https://qt.gtimg.cn/?q={','.join(INDEX_CODES)}"
        resp = requests.get(url, timeout=5)
        resp.encoding = 'gbk'
        matches = re.findall(r'v_(.*?)=\"(.*?)\";', resp.text)
        
        # 建立临时字典以便按顺序返回
        temp_dict = {}
        
        for code, raw_data in matches:
            v = raw_data.split('~')
            price, pct = "0.00", "0.00%"
            
            # 指数类逻辑
            if code.startswith(("s_", "gz")) and len(v) > 5:
                price = v[3]
                try:
                    p_val = float(v[5])
                    pct = f"{p_val:+.2f}%"
                except: pct = "0.00%"
                
            # 期货类逻辑
            elif code.startswith("fq") and len(v) > 2:
                price = v[0]
                try:
                    if float(v[1]) != 0:
                        change = (float(v[0]) / float(v[1]) - 1) * 100
                        pct = f"{change:+.2f}%"
                except: pass
            
            name = INDEX_NAME_MAP.get(code, code)
            temp_dict[code] = (code, name, price, pct)

        for code in INDEX_CODES:
            if code in temp_dict:
                data_list.append(temp_dict[code])
            else:
                data_list.append((code, INDEX_NAME_MAP.get(code, "未知"), "0.00", "0.00%"))
                
    except Exception as e:
        pass
        
    return data_list

# --- 爬虫相关函数 (分钟线数据) ---

def generate_standard_time_axis() -> List[str]:
    times = []
    # 上午 09:30 - 11:30
    start_am = datetime.datetime.strptime("09:30", "%H:%M")
    end_am = datetime.datetime.strptime("11:30", "%H:%M")
    current = start_am
    while current <= end_am:
        times.append(current.strftime("%H%M"))
        current += datetime.timedelta(minutes=1)
    
    # 下午 13:00 - 15:00
    start_pm = datetime.datetime.strptime("13:00", "%H:%M")
    end_pm = datetime.datetime.strptime("15:00", "%H:%M")
    current = start_pm
    while current <= end_pm:
        times.append(current.strftime("%H%M"))
        current += datetime.timedelta(minutes=1)
    return times

STANDARD_TIME_AXIS = generate_standard_time_axis()
TIME_TO_INDEX = {t: i for i, t in enumerate(STANDARD_TIME_AXIS)}

def process_single_stock_response(code: str, json_data: dict) -> List[Any]:
    aligned_data = [None] * len(STANDARD_TIME_AXIS)
    try:
        if 'data' in json_data and code in json_data['data']:
            stock_data_root = json_data['data'][code]
            if 'data' in stock_data_root and 'data' in stock_data_root['data']:
                minute_data_list = stock_data_root['data']['data']
                for _item in minute_data_list:
                    item = _item.split(' ')
                    if len(item) < 2: continue
                    time_str = item[0]
                    record = {
                        "time": time_str, 
                        "price": float(item[1]),
                        "累计成交量(手)": int(item[2]) if len(item) > 2 else 0,
                        "累计成交额度(元)": float(item[3]) if len(item) > 3 else 0.0
                    }
                    if time_str in TIME_TO_INDEX:
                        idx = TIME_TO_INDEX[time_str]
                        aligned_data[idx] = record
    except Exception as e:
        pass
    return aligned_data

def fetch_minute_data_serial_in_thread(stock_codes: List[str]) -> Dict[str, List[Any]]:
    base_url = "https://web.ifzq.gtimg.cn/appstock/app/minute/query?code="
    headers = {
        "Referer": "https://gu.qq.com/",
        "User-Agent": "Mozilla/5.0"
    }
    batch_results = {}
    for code in stock_codes:
        url = f"{base_url}{code}&r={random.random()}"
        batch_results[code] = [None] * len(STANDARD_TIME_AXIS)
        try:
            response = requests.get(url, headers=headers, timeout=2)
            if response.status_code == 200:
                row_data = process_single_stock_response(code, response.json())
                batch_results[code] = row_data
        except Exception:
            pass
    return batch_results

def batch_fetch_minute_data_multithread(total_stock_code_list: List[str], max_workers: int = 16) -> pd.DataFrame:
    all_results_dict = {} 
    batch_size = 10 
    batches = [total_stock_code_list[i:i+batch_size] 
               for i in range(0, len(total_stock_code_list), batch_size)]

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(fetch_minute_data_serial_in_thread, batch): batch for batch in batches}
        for future in as_completed(futures):
            try:
                batch_data = future.result()
                if batch_data:
                    all_results_dict.update(batch_data)
            except Exception:
                pass
    
    if not all_results_dict:
        return pd.DataFrame()
    return pd.DataFrame.from_dict(all_results_dict, orient='index', columns=STANDARD_TIME_AXIS)

# --- 共享内存定义 ---

# 1. 股票基础信息（快照）
STOCK_DTYPE = np.dtype([
    ("股票代码", "U10"), ("股票名称", "U20"),
    ("当前价", "f8"), ("昨收", "f8"), ("今开", "f8"),
    ("成交量(手)", "i8"), ("外盘", "i8"), ("内盘", "i8"),
    ("卖五金额", "U30"), ("卖四金额", "U30"), ("卖三金额", "U30"), ("卖二金额", "U30"), ("卖一金额", "U30"),
    ("买一金额", "U30"), ("买二金额", "U30"), ("买三金额", "U30"), ("买四金额", "U30"), ("买五金额", "U30"),
    ("买一价", "f8"), ("买一量(手)", "i8"),
    ("买二价", "f8"), ("买二量(手)", "i8"),
    ("买三价", "f8"), ("买三量(手)", "i8"),
    ("买四价", "f8"), ("买四量(手)", "i8"),
    ("买五价", "f8"), ("买五量(手)", "i8"),
    ("卖一价", "f8"), ("卖一量(手)", "i8"),
    ("卖二价", "f8"), ("卖二量(手)", "i8"),
    ("卖三价", "f8"), ("卖三量(手)", "i8"),
    ("卖四价", "f8"), ("卖四量(手)", "i8"),
    ("卖五价", "f8"), ("卖五量(手)", "i8"),
    ("时间", "U20"),
    ("涨跌", "f8"), ("涨跌幅", "f8"), ("最高", "f8"), ("最低", "f8"),
    ("成交信息", "U50"),
    ("成交量", "f8"), ("成交额(万)", "f8"), ("换手率", "f8"),
    ("市盈率", "f8"), ("振幅", "f8"), ("流通市值(亿)", "f8"),
    ("总市值(亿)", "f8"), ("市净率", "f8"), ("委差", "f8"), ("委比", "f8")
])

# 2. 股票分钟线数据单元
MINUTE_DTYPE = np.dtype([
    ("price", "f4"),
    ("volume", "i8"),
    ("amount", "f8"),
])

# 3. 指数/商品数据单元
INDEX_DTYPE = np.dtype([
    ("code", "U20"),
    ("name", "U20"),
    ("price", "U20"),
    ("pct", "U20")
])

# 4. 股票涨速数据单元 (新增)
SPEED_DTYPE = np.dtype([
    ("speed", "f8") # config.SPEED_WINDOW分钟涨速 (%)
])

# --- 子进程执行函数 (集成快照、分时、指数和涨速) ---

def update_stock_data_process(
    shm_name_snapshot, shape_snapshot, 
    shm_name_minute, shape_minute,
    shm_name_index, shape_index,
    shm_name_speed, shape_speed, # 新增涨速共享内存参数
    stock_codes, initial_code_map, is_running
):
    """
    独立进程：同时获取快照数据、分钟线数据、指数数据，并计算涨速
    """
    # 1. 链接快照共享内存
    existing_shm_snap = shared_memory.SharedMemory(name=shm_name_snapshot)
    shm_array_snap = np.ndarray(shape_snapshot, dtype=STOCK_DTYPE, buffer=existing_shm_snap.buf)

    # 2. 链接分钟线共享内存
    existing_shm_min = shared_memory.SharedMemory(name=shm_name_minute)
    shm_array_min = np.ndarray(shape_minute, dtype=MINUTE_DTYPE, buffer=existing_shm_min.buf)

    # 3. 链接指数共享内存
    existing_shm_index = shared_memory.SharedMemory(name=shm_name_index)
    shm_array_index = np.ndarray(shape_index, dtype=INDEX_DTYPE, buffer=existing_shm_index.buf)
    
    # 4. 链接涨速共享内存 (新增)
    existing_shm_speed = shared_memory.SharedMemory(name=shm_name_speed)
    shm_array_speed = np.ndarray(shape_speed, dtype=SPEED_DTYPE, buffer=existing_shm_speed.buf)

    # 本地索引映射副本 (Code -> Row Index)
    local_code_map = initial_code_map.copy()
    current_count = len(local_code_map)
    max_capacity = shape_snapshot[0]
    
    # 计时器
    last_minute_update_time = 0.0

    print(f"[子进程] 启动成功，监控数据行数: {current_count}，指数数: {shape_index[0]}")

    while is_running.value:
        try:
            start_time = time.time()
            
            # --- 任务 A: 抓取股票快照数据 (高频) ---
            df_snap = batch_fetch_stock_data_multithread(stock_codes, max_workers=5)
            
            if not df_snap.empty:
                for name in STOCK_DTYPE.names:
                    if name not in df_snap.columns:
                        if np.issubdtype(STOCK_DTYPE[name], np.number):
                            df_snap[name] = 0
                        else:
                            df_snap[name] = ""
                
                records = list(df_snap[list(STOCK_DTYPE.names)].itertuples(index=False, name=None))
                snap_codes = df_snap['股票代码'].tolist()
                
                for i, code in enumerate(snap_codes):
                    target_idx = -1
                    if code in local_code_map:
                        target_idx = local_code_map[code]
                    else:
                        if current_count < max_capacity:
                            target_idx = current_count
                            local_code_map[code] = target_idx
                            current_count += 1
                    
                    if target_idx != -1:
                        shm_array_snap[target_idx] = records[i]

            # --- 任务 B: 抓取指数数据 (与快照同频) ---
            index_data_list = fetch_index_data_batch()
            if index_data_list:
                for i, record in enumerate(index_data_list):
                    if i < shape_index[0]:
                        shm_array_index[i] = record

            # --- 任务 C: 抓取分钟线数据 & 计算涨速 (低频) ---
            if ((time.time() - last_minute_update_time > config.MINUTE_UPDATE_INTERVAL) or (last_minute_update_time == 0)):
                df_min = batch_fetch_minute_data_multithread(stock_codes, max_workers=10)
                
                if not df_min.empty:
                    for full_code, row_series in df_min.iterrows():
                        pure_code = full_code[2:] if (full_code.startswith('sh') or full_code.startswith('sz')) else full_code
                        
                        if pure_code in local_code_map:
                            idx = local_code_map[pure_code]
                            temp_row = np.zeros(242, dtype=MINUTE_DTYPE)
                            
                            valid_indices = [i for i, x in enumerate(row_series) if x is not None]
                            current_speed = 0.0 # 初始化涨速

                            if valid_indices:
                                # 1. 填充分钟线数据
                                for t_idx in valid_indices:
                                    item = row_series.iloc[t_idx]
                                    temp_row[t_idx]['price'] = item['price']
                                    temp_row[t_idx]['volume'] = item['累计成交量(手)']
                                    temp_row[t_idx]['amount'] = item['累计成交额度(元)']
                                
                                # 2. 计算涨速 (最近一次价格 vs config.SPEED_WINDOW分钟前价格)
                                latest_idx = valid_indices[-1]
                                current_price = temp_row[latest_idx]['price']
                                
                                # 寻找config.SPEED_WINDOW分钟前的索引 (大约回退5个有效分钟点，或者按时间轴回退5格)
                                # 这里采用简单的回退5格逻辑，如果数据不足则取开始
                                past_idx = -1
                                if len(valid_indices) > config.SPEED_WINDOW:
                                     # 尝试找时间轴上config.SPEED_WINDOW分钟前的点，如果不存在，则找第5个有效点之前
                                    target_past_idx = latest_idx - config.SPEED_WINDOW
                                    if target_past_idx >= 0 and temp_row[target_past_idx]['price'] > 0:
                                        past_idx = target_past_idx
                                    else:
                                        # 如果严格config.SPEED_WINDOW分钟前没数据，取有效列表倒数第6个
                                        past_idx = valid_indices[-6]
                                elif len(valid_indices) > 0:
                                    past_idx = valid_indices[0] # 数据不足config.SPEED_WINDOW分钟，取第一个点
                                
                                if past_idx != -1:
                                    past_price = temp_row[past_idx]['price']
                                    if past_price > 0:
                                        current_speed = ((current_price - past_price) / past_price) * 100

                            shm_array_min[idx] = temp_row
                            shm_array_speed[idx]['speed'] = current_speed
                            
                last_minute_update_time = time.time()

            # 控制循环频率
            elapsed = time.time() - start_time
            sleep_time = max(1, config.COLLECTION_INTERVAL - elapsed)
            time.sleep(sleep_time)
            
        except Exception as e:
            print(f"[子进程] 更新循环异常: {e}")

    print("[子进程] 退出")
    existing_shm_snap.close()
    existing_shm_min.close()
    existing_shm_index.close()
    existing_shm_speed.close() # 新增关闭

# --- 主程序状态管理 ---

total_stock_list_raw, _, _ = load_total_stock()
total_stock_list_filtered = filter_stocks(total_stock_list_raw)
total_stock_code_list = [(item['jys'] + item['dm']) for item in total_stock_list_filtered]

@dataclass
class AppState:
    running: bool = True
    scroll_offset: Dict[int, int] = field(default_factory=dict)
    lock: bool = False
    page_offset: int = 0
    curr_row: int = 0
    curr_col: int = 0
    active_idx: int = 0

    _shm_snap: Optional[shared_memory.SharedMemory] = None
    _shm_min: Optional[shared_memory.SharedMemory] = None
    _shm_index: Optional[shared_memory.SharedMemory] = None
    _shm_speed: Optional[shared_memory.SharedMemory] = None # 新增
    
    _process: Optional[Process] = None
    _is_running_val: Optional[Value] = None
    
    _shape_snap: tuple = field(default=(0,))
    _shape_min: tuple = field(default=(0, 242)) 
    _shape_index: tuple = field(default=(0,))
    _shape_speed: tuple = field(default=(0,)) # 新增
    
    instance = None 
    
    code_map: Dict[str, int] = field(default_factory=dict)
    name_map: Dict[str, int] = field(default_factory=dict)
    
    index_code_map: Dict[str, int] = field(default_factory=dict)
    
    total_rows: int = 0

    def __new__(cls, *args, **kwargs):
        if cls.instance is None:
            cls.instance = super(AppState, cls).__new__(cls)
        return cls.instance
        
    def __post_init__(self):
        if (not self.lock):
            self._init_shared_memory()

    def page_up(self):
        self.page_offset = max(0, self.page_offset - 1)

    def page_down(self):
        total_items = len(config.STOCK_PAGES)
        if total_items == 0:
            self.page_offset = 0
            return
        max_offset = (total_items - 1) // config.PAGE_CONCEPT_NUM
        self.page_offset = min(self.page_offset + 1, max_offset)

    @classmethod
    def get_instance(cls):
        if cls.instance is None:
            cls()
        return cls.instance

    def _init_shared_memory(self):
        # 1. 建立静态索引 (Stocks)
        raw_codes = []
        names = []
        self.lock = True
        
        for idx, item in enumerate(total_stock_list_filtered):
            pure_code = item['dm'] 
            name = item['mc']
            
            self.code_map[pure_code] = idx
            self.name_map[name] = idx
            
            raw_codes.append(pure_code)
            names.append(name)

        num_stocks = len(total_stock_list_filtered)
        buffer_size = 20 
        self.total_rows = num_stocks + buffer_size
        
        self._shape_snap = (self.total_rows, )
        self._shape_min = (self.total_rows, 242)
        self._shape_speed = (self.total_rows, ) # 新增形状
        
        # 建立指数映射 (Index)
        for i, code in enumerate(INDEX_CODES):
            self.index_code_map[code] = i
        self._shape_index = (len(INDEX_CODES), )

        # 2. 创建共享内存 (Snapshot)
        dummy_snap = np.zeros(self._shape_snap, dtype=STOCK_DTYPE)
        self._shm_snap = self._create_or_attach_shm(dummy_snap.nbytes, 'snap')
        
        # 3. 创建共享内存 (Minute Trend)
        dummy_min = np.zeros(self._shape_min, dtype=MINUTE_DTYPE)
        self._shm_min = self._create_or_attach_shm(dummy_min.nbytes, 'min')

        # 4. 创建共享内存 (Index)
        dummy_index = np.zeros(self._shape_index, dtype=INDEX_DTYPE)
        self._shm_index = self._create_or_attach_shm(dummy_index.nbytes, 'index')

        # 5. 创建共享内存 (Speed) - 新增
        dummy_speed = np.zeros(self._shape_speed, dtype=SPEED_DTYPE)
        self._shm_speed = self._create_or_attach_shm(dummy_speed.nbytes, 'speed')

        # 6. 初始化内存中的静态信息
        shm_array_snap = np.ndarray(self._shape_snap, dtype=STOCK_DTYPE, buffer=self._shm_snap.buf)
        shm_array_snap[:] = dummy_snap[:]
        
        for i in range(num_stocks):
            shm_array_snap[i]['股票代码'] = raw_codes[i]
            shm_array_snap[i]['股票名称'] = names[i]
            
        # 初始化指数静态信息
        shm_array_index = np.ndarray(self._shape_index, dtype=INDEX_DTYPE, buffer=self._shm_index.buf)
        shm_array_index[:] = dummy_index[:]
        for i, code in enumerate(INDEX_CODES):
            shm_array_index[i]['code'] = code
            shm_array_index[i]['name'] = INDEX_NAME_MAP.get(code, code)
        
        # 初始化涨速 (清零)
        shm_array_speed = np.ndarray(self._shape_speed, dtype=SPEED_DTYPE, buffer=self._shm_speed.buf)
        shm_array_speed[:] = dummy_speed[:]

        # 7. 启动子进程 
        self._is_running_val = Value(ctypes.c_bool, True)

        self._process = Process(
            target=update_stock_data_process,
            args=(
                self._shm_snap.name, self._shape_snap, 
                self._shm_min.name, self._shape_min,
                self._shm_index.name, self._shape_index,
                self._shm_speed.name, self._shape_speed, # 传入 Speed SHM
                total_stock_code_list,
                self.code_map,
                self._is_running_val
            )
        )
        self._process.daemon = True
        self._process.start()
        print(f"[主进程] 数据更新进程已启动 (PID: {self._process.pid})")

    def _create_or_attach_shm(self, size, suffix=''):
        try:
            return shared_memory.SharedMemory(create=True, size=size)
        except FileExistsError:
             return shared_memory.SharedMemory(create=True, size=size)

    @property
    def stocks(self) -> np.ndarray:
        if not self._shm_snap: return np.array([], dtype=STOCK_DTYPE)
        return np.ndarray(self._shape_snap, dtype=STOCK_DTYPE, buffer=self._shm_snap.buf)

    @property
    def minutes(self) -> np.ndarray:
        if not self._shm_min: return np.array([], dtype=MINUTE_DTYPE)
        return np.ndarray(self._shape_min, dtype=MINUTE_DTYPE, buffer=self._shm_min.buf)

    @property
    def indices(self) -> np.ndarray:
        if not self._shm_index: return np.array([], dtype=INDEX_DTYPE)
        return np.ndarray(self._shape_index, dtype=INDEX_DTYPE, buffer=self._shm_index.buf)

    @property
    def speeds(self) -> np.ndarray:
        """新增属性：获取涨速数组"""
        if not self._shm_speed: return np.array([], dtype=SPEED_DTYPE)
        return np.ndarray(self._shape_speed, dtype=SPEED_DTYPE, buffer=self._shm_speed.buf)

    @property
    def stock_pages(self):
        total_pages = {}
        if not config.STOCK_PAGES: return {}
        for concept in list(config.STOCK_PAGES.keys())[self.page_offset * config.PAGE_CONCEPT_NUM: (self.page_offset + 1) * config.PAGE_CONCEPT_NUM]:
            total_pages.update({concept:[self.get_row_by_code(code) for code in config.STOCK_PAGES[concept].values()]})
        return total_pages

    def get_row_by_code(self, code: str):
        idx = self.code_map.get(code, self.total_rows - 1)
        if idx is not None:
            return self.stocks[idx]
        return None
    
    def get_minute_data_by_code(self, code: str) -> np.ndarray:
        idx = self.code_map.get(code, self.total_rows - 1)
        if idx is not None:
            return self.minutes[idx]
        return None
    
    def get_speed_by_code(self, code: str) -> float:
        """新增方法：获取单个股票涨速"""
        idx = self.code_map.get(code, self.total_rows - 1)
        if idx is not None and idx < len(self.speeds):
            return self.speeds[idx]['speed']
        return 0.0

    def get_index_by_code(self, code: str):
        idx = self.index_code_map.get(code, 's_sh000001')
        if idx is not None:
            return self.indices[idx]
        return None

    def cleanup(self):
        if self._is_running_val:
            self._is_running_val.value = False
        
        if self._process and self._process.is_alive():
            self._process.join(timeout=2)
            if self._process.is_alive():
                self._process.terminate()
        
        for shm in [self._shm_snap, self._shm_min, self._shm_index, self._shm_speed]:
            if shm:
                try:
                    shm.close()
                    shm.unlink()
                except: pass

# --- 测试入口 ---
if __name__ == "__main__":
    try:
        app_state = AppState.get_instance()
        print("等待数据更新 (Snapshot/Index: 3s, Minute/Speed: 60s)...")
        
        # 模拟等待时间以便子进程计算出涨速
        for i in range(12): 
            time.sleep(5)
            # 测试代码：贵州茅台 (600519)
            test_code = '600519'
            snap = app_state.get_row_by_code(test_code)
            speed = app_state.get_speed_by_code(test_code)
            
            ts = datetime.datetime.now().strftime('%H:%M:%S')
            
            p_str = f"{snap['当前价']}" if snap is not None else "N/A"
            print(f"[{ts}] Loop {i+1}: 茅台价格={p_str}, config.SPEED_WINDOW分钟涨速={speed:.3f}%")

    except KeyboardInterrupt:
        print("停止中...")
    finally:
        print("清理中...")
        if 'app_state' in locals() and app_state:
            app_state.cleanup()