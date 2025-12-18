# word_analysis.py
import pandas as pd
import jieba
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from collections import Counter
import re
import os

plt.rcParams['font.sans-serif'] = ['SimHei']

# 停用词表
STOPWORDS = {
    '的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', '一个', '上', '也', '很', '到',
    '说', '要', '去', '你', '会', '着', '没有', '看', '好', '啊', '呀', '吧', '呢', '啦', '真的', '还是',
    '这个', '那个', '什么', '就是', '可以', '喜欢', '特别', '超级', '非常', '太', '了', '啦', '～', '！',
    '？', '哈', '哈哈哈', '笑死', '呜呜', '呜呜呜', '嗯', '哦', '哎', '呀', '诶', '嘛', '啦啦', '嘿嘿',
    '呜', '啊啊', '啊啊啊', '嘻嘻', '呜呜呜呜', '哈哈', '哈哈哈', '哭', '哭哭', '抱抱', '呜呜呜呜呜'
}

def load_font_path():
    # 尝试常见中文字体路径
    candidates = [
        'simhei.ttf',
        '/System/Library/Fonts/PingFang.ttc',
        'C:/Windows/Fonts/simhei.ttf',
        '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc'
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None

def clean_text(text):
    text = re.sub(r'http\S+', '', str(text))
    text = re.sub(r'@[^\s]+', '', text)
    text = re.sub(r'[^\w\s\u4e00-\u9fa5]', '', text)
    return text.strip()

def chinese_tokenize(text):
    words = jieba.lcut(text)
    return [w for w in words if len(w) > 1 and w not in STOPWORDS]

def main():
    df = pd.read_csv('bilibili_comments.csv')
    print(f"加载 {len(df)} 条评论")
    
    df['clean'] = df['comment'].apply(clean_text)
    df = df[df['clean'].str.len() > 0]

    all_words = []
    for text in df['clean']:
        all_words.extend(chinese_tokenize(text))
    
    counter = Counter(all_words)
    top30 = counter.most_common(30)
    print("高频词 Top 30:")
    for i, (word, freq) in enumerate(top30, 1):
        print(f"{i:2d}. {word}: {freq}")

    # 条形图
    words, freqs = zip(*top30)
    plt.figure(figsize=(12, 8))
    plt.barh(range(len(words)), freqs, color='skyblue')
    plt.yticks(range(len(words)), words)
    plt.gca().invert_yaxis()
    plt.title('评论高频词 Top 30')
    plt.xlabel('词频')
    plt.tight_layout()
    plt.savefig('top_words.png', dpi=300)
    plt.show()

    # 词云
    font_path = load_font_path()
    if not font_path:
        print("警告：未找到中文字体，词云可能无法显示中文")
    wc = WordCloud(
        font_path=font_path,
        background_color='white',
        width=1200,
        height=800,
        max_words=200,
        colormap='viridis'
    ).generate_from_frequencies(counter)

    plt.figure(figsize=(10, 7))
    plt.imshow(wc, interpolation='bilinear')
    plt.axis('off')
    plt.title('B站评论词云')
    plt.savefig('wordcloud.png', dpi=300, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    main()