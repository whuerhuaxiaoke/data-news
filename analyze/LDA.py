# lda_topic_modeling.py
import pandas as pd
import jieba
import re
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei']

STOPWORDS = {
    '的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', '一个', '上', '也', '很', '到',
    '说', '要', '去', '你', '会', '着', '没有', '看', '好', '啊', '呀', '吧', '呢', '啦', '真的', '还是',
    '这个', '那个', '什么', '就是', '可以', '喜欢', '特别', '超级', '非常', '太', '了', '啦', '～', '！',
    '？', '哈', '哈哈哈', '呜呜', '嗯', '哦', '哎', '呀', '诶', '嘛', '啦啦', '嘿嘿', '呜', '啊啊'
}

def clean_text(text):
    text = re.sub(r'http\S+', '', str(text))
    text = re.sub(r'[^\w\s\u4e00-\u9fa5]', '', text)
    return text.strip()

def tokenize(text):
    words = jieba.lcut(text)
    return ' '.join([w for w in words if len(w) > 1 and w not in STOPWORDS])

def print_top_words(model, feature_names, n_top_words=10):
    topics = []
    for topic_idx, topic in enumerate(model.components_):
        top_features_ind = topic.argsort()[:-n_top_words - 1:-1]
        top_features = [feature_names[i] for i in top_features_ind]
        weights = topic[top_features_ind]
        topics.append(list(zip(top_features, weights)))
        print(f"\n主题 #{topic_idx + 1}:")
        for feature, weight in zip(top_features, weights):
            print(f"  {feature}: {weight:.3f}")
    return topics

def main():
    df = pd.read_csv('bilibili_comments.csv')
    print(f"加载 {len(df)} 条评论")

    df['clean'] = df['comment'].apply(clean_text)
    df = df[df['clean'].str.len() > 5]  # 过滤过短评论

    df['tokens'] = df['clean'].apply(tokenize)
    texts = df['tokens'].tolist()

    # 向量化
    vectorizer = CountVectorizer(
        max_df=0.95,    # 忽略出现在95%以上文档的词
        min_df=5,       # 忽略出现少于5次的词
        token_pattern=r'\b\w+\b'  # 匹配单字以上
    )
    X = vectorizer.fit_transform(texts)
    print(f"词袋维度: {X.shape}")

    # LDA 主题建模
    n_topics = 5
    lda = LatentDirichletAllocation(
        n_components=n_topics,
        max_iter=20,
        learning_method='batch',
        random_state=42
    )
    lda.fit(X)

    # 输出主题
    feature_names = vectorizer.get_feature_names_out()
    topics = print_top_words(lda, feature_names, n_top_words=10)

    # 可视化：每个主题的前10词
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    for i, topic in enumerate(topics):
        words, weights = zip(*topic)
        axes[i].barh(range(len(words)), weights, color='skyblue')
        axes[i].set_yticks(range(len(words)))
        axes[i].set_yticklabels(words)
        axes[i].invert_yaxis()
        axes[i].set_title(f'主题 {i+1}')
    axes[-1].axis('off')
    plt.tight_layout()
    plt.savefig('lda_topics.png', dpi=300)
    plt.show()

    # 保存主题关键词
    with open('lda_topics.txt', 'w', encoding='utf-8') as f:
        for i, topic in enumerate(topics):
            f.write(f"主题 {i+1}:\n")
            for word, weight in topic:
                f.write(f"  {word}: {weight:.3f}\n")
            f.write("\n")
    print("\n主题关键词已保存至: lda_topics.txt")

if __name__ == "__main__":
    main()