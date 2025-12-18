# sentiment_analysis.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from snownlp import SnowNLP
import re
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def clean_text(text):
    if pd.isna(text):
        return ""
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'@[\w\u4e00-\u9fa5]+', '', text)
    text = re.sub(r'[^\w\s\u4e00-\u9fa5]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def get_sentiment(text):
    try:
        return SnowNLP(text).sentiments
    except:
        return 0.5

def main():
    df = pd.read_csv('bilibili_comments.csv')
    print(f"加载 {len(df)} 条评论")
    
    df['clean_comment'] = df['comment'].apply(clean_preprocess)
    df = df[df['clean_comment'].str.len() > 0]

    df['sentiment'] = df['clean_comment'].apply(get_sentiment)
    df['sentiment_label'] = df['sentiment'].apply(
        lambda x: '积极' if x > 0.6 else ('消极' if x < 0.4 else '中性')
    )

    # 可视化 1：情感分布饼图
    plt.figure(figsize=(8, 6))
    df['sentiment_label'].value_counts().plot.pie(
        autopct='%1.1f%%', startangle=90, colors=['#ff9999','#66b3ff','#99ff99']
    )
    plt.title('B站评论情感分布')
    plt.ylabel('')
    plt.savefig('sentiment_pie.png', dpi=300, bbox_inches='tight')
    plt.show()

    # 可视化 2：情感得分直方图
    plt.figure(figsize=(10, 5))
    sns.histplot(df['sentiment'], bins=40, kde=True, color='skyblue')
    plt.axvline(df['sentiment'].mean(), color='red', linestyle='--', label=f'均值={df["sentiment"].mean():.2f}')
    plt.title('情感得分分布')
    plt.xlabel('情感得分 (0=消极, 1=积极)')
    plt.legend()
    plt.savefig('sentiment_hist.png', dpi=300, bbox_inches='tight')
    plt.show()

    # 输出统计
    print("\n情感统计摘要:")
    print(df['sentiment_label'].value_counts())
    print(f"\n平均情感得分: {df['sentiment'].mean():.3f}")
    
    # 保存带情感标签的数据
    df.to_csv('comments_with_sentiment.csv', index=False, encoding='utf-8-sig')
    print("\n结果已保存至: comments_with_sentiment.csv")

def clean_preprocess(text):
    return clean_text(str(text))

if __name__ == "__main__":
    main()