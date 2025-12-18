# time_analysis.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei']

def parse_time_series(df):
    df['time'] = pd.to_datetime(df['time'], errors='coerce')
    df = df.dropna(subset=['time'])
    df = df.set_index('time')
    return df

def plot_hourly_activity(df):
    df['hour'] = df.index.hour
    hourly_counts = df.groupby('hour').size()
    
    plt.figure(figsize=(10, 5))
    plt.plot(hourly_counts.index, hourly_counts.values, marker='o', color='coral')
    plt.title('每小时评论数量（用户活跃度）')
    plt.xlabel('小时 (24h)')
    plt.ylabel('评论数')
    plt.xticks(range(0, 24, 2))
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig('hourly_activity.png', dpi=300)
    plt.show()

def plot_weekly_activity(df):
    df['weekday'] = df.index.day_name()
    order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    weekday_map = {
        'Monday': '周一', 'Tuesday': '周二', 'Wednesday': '周三',
        'Thursday': '周四', 'Friday': '周五', 'Saturday': '周六', 'Sunday': '周日'
    }
    df['weekday_zh'] = df['weekday'].map(weekday_map)
    
    daily_counts = df.groupby('weekday_zh').size()
    # 按周顺序排序
    weekday_order = ['周一', '周二', '周三', '周四', '周五', '周六', '周日']
    daily_counts = daily_counts.reindex(weekday_order, fill_value=0)
    
    plt.figure(figsize=(9, 5))
    sns.barplot(x=daily_counts.index, y=daily_counts.values, palette='Blues_d')
    plt.title('每周评论数量分布')
    plt.ylabel('评论数')
    plt.tight_layout()
    plt.savefig('weekly_activity.png', dpi=300)
    plt.show()

def plot_daily_trend(df):
    daily = df.resample('D').size()
    plt.figure(figsize=(12, 5))
    plt.plot(daily.index, daily.values, color='purple')
    plt.title('每日评论趋势')
    plt.xlabel('日期')
    plt.ylabel('评论数')
    plt.tight_layout()
    plt.savefig('daily_trend.png', dpi=300)
    plt.show()

def main():
    df = pd.read_csv('bilibili_comments.csv')
    print(f"原始数据: {len(df)} 条")
    
    df = parse_time_series(df)
    print(f"有效时间数据: {len(df)} 条")
    
    if df.empty:
        print("时间字段解析失败，请检查 'time' 列格式")
        return

    plot_hourly_activity(df.copy())
    plot_weekly_activity(df.copy())
    plot_daily_trend(df.copy())

    # 输出统计
    print("\n活跃时段统计:")
    df['hour'] = df.index.hour
    peak_hour = df['hour'].mode().iloc[0] if not df['hour'].mode().empty else "N/A"
    print(f"最活跃小时: {peak_hour} 点")

if __name__ == "__main__":
    main()