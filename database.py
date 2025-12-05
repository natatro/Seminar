import sqlite3
import pandas as pd
from datetime import datetime

# --- KHỞI TẠO DATABASE ---
def init_database():
    """Khởi tạo database SQLite"""
    conn = sqlite3.connect('sentiment_analysis.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS analysis_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        input_text TEXT NOT NULL,
        sentiment_label TEXT,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )''')
    conn.commit()
    conn.close()

def save_to_database(input_text, normalized_text, label, score):
    """Lưu kết quả phân tích vào database"""
    try:
        conn = sqlite3.connect('sentiment_analysis.db')
        c = conn.cursor()
        c.execute('''INSERT INTO analysis_history 
                     (input_text, sentiment_label) 
                     VALUES (?, ?)''',
                  (input_text, label))
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        print(f"Lỗi khi lưu vào database: {e}")
        return False

def get_history(limit=50):
    """Lấy lịch sử phân tích từ database"""
    try:
        conn = sqlite3.connect('sentiment_analysis.db')
        df = pd.read_sql_query(
            f'SELECT * FROM analysis_history ORDER BY timestamp ASC LIMIT {limit}',
            conn
        )
        conn.close()
        return df
    except Exception as e:
        print(f"Lỗi khi lấy lịch sử: {e}")
        return None

def get_history_paginated(offset=0, limit=50):
    """Lấy lịch sử phân tích với phân trang (50 dữ liệu lần đầu, 10 dữ liệu lần sau)"""
    try:
        conn = sqlite3.connect('sentiment_analysis.db')
        df = pd.read_sql_query(
            f'SELECT * FROM analysis_history ORDER BY timestamp ASC LIMIT {limit} OFFSET {offset}',
            conn
        )
        conn.close()
        return df
    except Exception as e:
        print(f"Lỗi khi lấy lịch sử phân trang: {e}")
        return None

def get_total_count():
    """Lấy tổng số bản ghi"""
    try:
        conn = sqlite3.connect('sentiment_analysis.db')
        c = conn.cursor()
        c.execute('SELECT COUNT(*) FROM analysis_history')
        count = c.fetchone()[0]
        conn.close()
        return count
    except Exception as e:
        print(f"Lỗi khi lấy tổng số: {e}")
        return 0

def get_statistics():
    """Lấy thống kê phân tích"""
    try:
        conn = sqlite3.connect('sentiment_analysis.db')
        df = pd.read_sql_query(
            'SELECT sentiment_label, COUNT(*) as count FROM analysis_history GROUP BY sentiment_label',
            conn
        )
        conn.close()
        return df
    except Exception as e:
        print(f"Lỗi khi lấy thống kê: {e}")
        return None

def delete_all_history():
    """Xóa toàn bộ lịch sử"""
    try:
        conn = sqlite3.connect('sentiment_analysis.db')
        c = conn.cursor()
        c.execute('DELETE FROM analysis_history')
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        print(f"Lỗi khi xóa lịch sử: {e}")
        return False
