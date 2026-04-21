import numpy as np
import pandas as pd
import random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 配置参数
MINHASH = True  # 使用迷你哈希降维
NFUNCS = 100    # 迷你哈希映射函数数量
K = 50          # 相似用户/电影数量
N_RECOMMEND = 10  # 推荐数量

# 数据路径
TRAIN_PATH = 'data/train_set.csv'
TEST_PATH = 'data/test_set.csv'
MOVIES_PATH = 'data/movies.csv'

class RecommenderSystem:
    def __init__(self):
        # 加载数据
        self.train_data = pd.read_csv(TRAIN_PATH)
        self.test_data = pd.read_csv(TEST_PATH)
        self.movies_data = pd.read_csv(MOVIES_PATH)
        
        # 数据预处理
        self._preprocess_data()
        
        # 初始化模型
        self.cf_model = None
        self.content_model = None
    
    def _preprocess_data(self):
        """数据预处理"""
        # 处理训练数据
        self.train_data.drop('timestamp', axis=1, inplace=True)
        self.train_data['rating'] = self.train_data['rating'].astype(float)
        
        # 处理测试数据
        self.test_data.drop('timestamp', axis=1, inplace=True)
        self.test_data['rating'] = self.test_data['rating'].astype(float)
        
        # 处理电影数据
        self.movies_data['genres'] = self.movies_data['genres'].fillna('(no genres listed)')
        
        # 构建用户-电影效用矩阵
        self.user_movie_matrix = self.train_data.pivot_table(
            index='userId', columns='movieId', values='rating'
        ).fillna(0)
        
        # 构建电影-用户效用矩阵（用于基于内容的推荐）
        self.movie_user_matrix = self.train_data.pivot_table(
            index='movieId', columns='userId', values='rating'
        ).fillna(0)
        
        # 构建电影类别特征
        self._build_movie_features()
        
        # 迷你哈希预处理
        if MINHASH:
            self._minhash_preprocess()
    
    def _build_movie_features(self):
        """构建电影特征矩阵（TF-IDF）"""
        # 提取所有唯一类别
        all_genres = set()
        for genres in self.movies_data['genres'].str.split('|'):
            all_genres.update(genres)
        all_genres = sorted(all_genres)
        
        # 构建电影-类别矩阵（0-1矩阵）
        movie_genre_matrix = np.zeros((len(self.movies_data), len(all_genres)))
        for i, genres in enumerate(self.movies_data['genres'].str.split('|')):
            for genre in genres:
                if genre in all_genres:
                    genre_idx = all_genres.index(genre)
                    movie_genre_matrix[i, genre_idx] = 1
        
        # 转换为DataFrame
        self.movie_genre_matrix = pd.DataFrame(
            movie_genre_matrix,
            index=self.movies_data['movieId'],
            columns=all_genres
        )
        
        # 计算TF-IDF
        tfidf_vectorizer = TfidfVectorizer()
        self.tfidf_matrix = tfidf_vectorizer.fit_transform(
            self.movies_data['genres'].apply(lambda x: ' '.join(x.split('|')))
        )
        self.tfidf_df = pd.DataFrame(
            self.tfidf_matrix.toarray(),
            index=self.movies_data['movieId'],
            columns=tfidf_vectorizer.get_feature_names_out()
        )
    
    def _minhash_preprocess(self):
        """迷你哈希预处理（修正索引）"""
        print("\nstart minihash...")
        
        # 任务一：用户-电影矩阵01化
        self.binary_user_movie = self.user_movie_matrix.copy()
        self.binary_user_movie = self.binary_user_movie.applymap(
            lambda x: 1 if x >= 2.6 else 0
        )
        
        # 确保索引是连续的整数
        self.binary_user_movie = self.binary_user_movie.reset_index(drop=True)
        print(f"Binary user-movie matrix shape: {self.binary_user_movie.shape}")#二进制用户-电影矩阵形状
        
        # 生成用户迷你哈希签名矩阵
        print("Generate user mini hash signature matrix...")
        self.user_signature_matrix = self._generate_signature_matrix(
            self.binary_user_movie.T, NFUNCS
        )
        
        # 任务二：电影-类别矩阵01化
        print("Generate movie mini hash signature matrix...")#生成电影迷你哈希签名矩阵
        self.movie_signature_matrix = self._generate_signature_matrix(
            self.movie_genre_matrix.reset_index(drop=True), NFUNCS
        )
        
        print("Mini hash preprocessing completed")
    
    def _generate_signature_matrix(self, binary_matrix, nfuncs):
        """生成迷你哈希签名矩阵（修正索引问题）"""
        # 确保使用整数位置索引而非标签索引
        if not isinstance(binary_matrix.index, pd.RangeIndex):
            binary_matrix = binary_matrix.reset_index(drop=True)
        
        rows, cols = binary_matrix.shape
        print(f"Generate signature matrix: rows={rows}, cols={cols}, nfuncs={nfuncs}")
        
        signature_matrix = np.full((nfuncs, cols), rows + 1)  # 初始化为最大索引+1
        
        for func_idx in range(nfuncs):
            # 生成随机排列
            perm = list(range(rows))
            random.shuffle(perm)
            shuffled_matrix = binary_matrix.iloc[perm]  # 使用iloc按位置索引
            
            found = set()
            for row_idx in range(rows):
                # 使用iloc获取行，并转换为numpy数组以便按位置访问
                row = shuffled_matrix.iloc[row_idx].values
                for col_idx in range(cols):
                    if row[col_idx] == 1 and col_idx not in found:
                        found.add(col_idx)
                        signature_matrix[func_idx, col_idx] = row_idx
                if len(found) == cols:
                    break  # 所有列都找到1
        
        return signature_matrix
    
    def _calculate_jaccard_similarity(self, sig_matrix, idx1, idx2):
        """使用迷你哈希计算Jaccard相似度"""
        return np.sum(sig_matrix[:, idx1] == sig_matrix[:, idx2]) / len(sig_matrix)
    
    def _calculate_pearson_similarity(self, ratings1, ratings2):
    # 过滤掉未评分的项
        mask = (ratings1 > 0) & (ratings2 > 0)
        if np.sum(mask) < 3:  # 至少3个共同评分
            return 0
        
        x = ratings1[mask]
        y = ratings2[mask]
        mean_x, mean_y = np.mean(x), np.mean(y)
        
        numerator = np.sum((x - mean_x) * (y - mean_y))
        denominator = np.sqrt(np.sum((x - mean_x) **2) * np.sum((y - mean_y)** 2))
        return numerator / denominator if denominator != 0 else 0
    
    def _calculate_cosine_similarity(self, vec1, vec2):
        """计算余弦相似度"""
        return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
    
    def train_collaborative_filtering(self):
        """训练基于用户的协同过滤模型"""
        print("\nTrain a user-based collaborative filtering model...")
        user_num = self.user_movie_matrix.shape[0]
        self.cf_similarity = np.zeros((user_num, user_num))
        
        for i in range(user_num):
            if i % 100 == 0:
                print(f"Calculate similarity: {i}/{user_num}")
            for j in range(i + 1, user_num):
                if i != j:
                    ratings_i = self.user_movie_matrix.iloc[i].values
                    ratings_j = self.user_movie_matrix.iloc[j].values
                    
                    if MINHASH:
                        # 使用迷你哈希计算相似度
                        sim = self._calculate_jaccard_similarity(
                            self.user_signature_matrix, i, j
                        )
                    else:
                        sim = self._calculate_pearson_similarity(ratings_i, ratings_j)
                    
                    self.cf_similarity[i, j] = sim
                    self.cf_similarity[j, i] = sim
        
        print("Collaborative filtering model training completed")
    
    def train_content_based(self):
        """训练基于内容的推荐模型"""
        print("\nTrain a content-based recommendation model...")
        movie_num = self.tfidf_df.shape[0]
        self.content_similarity = cosine_similarity(self.tfidf_df)#计算电影间的余弦相似度
        self.content_similarity = pd.DataFrame(
            self.content_similarity,
            index=self.tfidf_df.index,
            columns=self.tfidf_df.index
        )
        print("The content-based recommendation model training is complete.")
    
    def predict_cf_rating(self, user_id, movie_id):
        """使用协同过滤预测评分"""
        # 检查用户是否存在
        if user_id not in self.user_movie_matrix.index:
            print(f"user {user_id} doesn't exist")
            return 0
        
        user_idx = self.user_movie_matrix.index.get_loc(user_id)
        
        # 获取用户评分
        user_ratings = self.user_movie_matrix.iloc[user_idx].values
        
        # 检查电影是否存在
        if movie_id not in self.user_movie_matrix.columns:
            print(f"film {movie_id} doesn't exist")
            return 0
        
        movie_col = self.user_movie_matrix.columns.get_loc(movie_id)
        
        # 如果用户已评分，直接返回
        if user_ratings[movie_col] > 0:
            return user_ratings[movie_col]
        
        # 获取相似用户
        similar_users = list(enumerate(self.cf_similarity[user_idx]))
        similar_users = [
            (i, sim) for i, sim in similar_users 
            if i != user_idx and sim > 0
        ]
        similar_users.sort(key=lambda x: x[1], reverse=True)
        similar_users = similar_users[:K]
        
        if not similar_users:
            print(f"user {user_id} No similar users found")
            return np.mean(user_ratings[user_ratings > 0])
        
        # 计算加权平均评分
        numerator = 0
        denominator = 0
        
        for sim_user_idx, sim in similar_users:
            sim_user_ratings = self.user_movie_matrix.iloc[sim_user_idx].values
            sim_rating = sim_user_ratings[movie_col]
            
            if sim_rating > 0:
                numerator += sim_rating * sim
                denominator += sim
        
        if denominator == 0:
            return np.mean(user_ratings[user_ratings > 0])
        
        return numerator / denominator
    
    def predict_content_rating(self, user_id, movie_id):
        """使用基于内容的推荐预测评分"""
        # 检查电影是否存在
        if movie_id not in self.movies_data['movieId'].values:
            print(f"film {movie_id} doesn't")
            return 0
        
        # 检查用户是否有评分记录
        user_ratings = self.train_data[self.train_data['userId'] == user_id]
        if user_ratings.empty:
            print(f"user {user_id} No rating records")
            return 0.0  # 默认评分
        
        # 获取用户已评分电影
        user_movies = user_ratings['movieId'].values
        user_ratings = user_ratings['rating'].values
        
        # 获取目标电影的索引
        if movie_id not in self.content_similarity.index:
            print(f"film {movie_id} Not in the similarity matrix")
            return np.mean(user_ratings)
            
        # 计算已评分电影与目标电影的相似度
        similar_movies = []
        for i, movie in enumerate(user_movies):
            if movie not in self.content_similarity.index:
                continue
                
            sim = self.content_similarity.loc[movie, movie_id]
            
            if sim > 0:
                similar_movies.append((sim, user_ratings[i]))
        
        if not similar_movies:
            # 没有相似电影，返回用户平均评分
            return np.mean(user_ratings)
        
        # 计算加权平均评分
        numerator = sum(sim * rating for sim, rating in similar_movies)
        denominator = sum(sim for sim, _ in similar_movies)
        
        return numerator / denominator
    
    def recommend_cf(self, user_id, n=N_RECOMMEND):
        """使用协同过滤进行推荐"""
        print(f"\nfor users {user_id} Recommend movies (collaborative filtering)...")
        
        # 预测所有未评分电影的评分
        predictions = {}
        user_ratings = self.user_movie_matrix.loc[user_id].to_dict()
        
        for movie_id, rating in user_ratings.items():
            if rating == 0:  # 未评分电影
                pred_rating = self.predict_cf_rating(user_id, movie_id)
                predictions[movie_id] = pred_rating
        
        # 排序并获取前n个推荐
        recommendations = sorted(predictions.items(), key=lambda x: x[1], reverse=True)[:n]
        
        # 输出推荐结果
        print(f"{'rank':<5}{'film ID':<10}{'film name':<50}{'Predicted score':<10}")
        print("-" * 80)
        for i, (movie_id, score) in enumerate(recommendations):
            try:
                movie_name = self.movies_data[self.movies_data['movieId'] == movie_id]['title'].values[0]
            except IndexError:
                movie_name = "Unknown movie"
            print(f"{i+1:<5}{movie_id:<10}{movie_name[:45]:<50}{score:<10.4f}")
        
        return recommendations
    
    def recommend_content(self, user_id, n=N_RECOMMEND):
        """使用基于内容的推荐进行推荐"""
        print(f"\nfor users {user_id} Recommend movies (based on content)...")
        
        # 预测所有未评分电影的评分
        predictions = {}
        user_ratings = self.train_data[self.train_data['userId'] == user_id]
        
        if user_ratings.empty:
            print(f"user {user_id} No rating records available, unable to recommend")
            return []
        
        # 获取所有电影ID
        all_movies = self.movies_data['movieId'].values
        
        for movie_id in all_movies:
            # 检查用户是否已评分
            if len(user_ratings[user_ratings['movieId'] == movie_id]) > 0:
                continue  # 已评分，不推荐
            
            # 预测评分
            pred_rating = self.predict_content_rating(user_id, movie_id)
            predictions[movie_id] = pred_rating
        
        # 排序并获取前n个推荐
        recommendations = sorted(predictions.items(), key=lambda x: x[1], reverse=True)[:n]
        
        # 输出推荐结果
        print(f"{'rank':<5}{'film ID':<10}{'film name':<50}{'Predicted score':<10}")
        print("-" * 80)
        for i, (movie_id, score) in enumerate(recommendations):
            try:
                movie_name = self.movies_data[self.movies_data['movieId'] == movie_id]['title'].values[0]
            except IndexError:
                movie_name = "unknown film"
            print(f"{i+1:<5}{movie_id:<10}{movie_name[:45]:<50}{score:<10.4f}")
        
        return recommendations
    
    def evaluate_cf(self):
        """评估协同过滤算法"""
        print("\nEvaluate collaborative filtering algorithms...")
        predictions = []
        actual_ratings = self.test_data['rating'].values
        
        for i, row in self.test_data.iterrows():
            if i % 100 == 0:
                print(f"Process the test set number {i+1}/{len(self.test_data)} record...")
                
            user_id = row['userId']
            movie_id = row['movieId']
            
            pred = self.predict_cf_rating(user_id, movie_id)
            predictions.append(pred)
        
        # 计算SSE
        sse = np.sum((np.array(predictions) - actual_ratings) ** 2)
        print(f"Evaluate collaborative filtering algorithms SSE: {sse:.4f}")
        return sse
    
    def evaluate_content(self):
        """评估基于内容的推荐算法"""
        print("\nEvaluating content-based recommendation algorithms...")
        predictions = []
        actual_ratings = self.test_data['rating'].values
        
        for i, row in self.test_data.iterrows():
            if i % 100 == 0:
                print(f"Process the test set number {i+1}/{len(self.test_data)} record...")
                
            user_id = row['userId']
            movie_id = row['movieId']
            
            pred = self.predict_content_rating(user_id, movie_id)
            predictions.append(pred)
        
        # 计算SSE
        sse = np.sum((np.array(predictions) - actual_ratings) ** 2)
        print(f"Content-based recommendation algorithm SSE: {sse:.4f}")
        return sse

# 主程序
if __name__ == "__main__":
    # 初始化推荐系统
    print("Initialize the recommendation system...")
    rs = RecommenderSystem()
    
    # 训练模型
    rs.train_collaborative_filtering()
    rs.train_content_based()
    
    
    sample_user_id = 564   # 示例用户ID
    
    # 进行推荐
    rs.recommend_cf(sample_user_id)
    rs.recommend_content(sample_user_id)
    
    # 评估模型
    print("\n===== Model evaluation =====")
    cf_sse = rs.evaluate_cf()
    content_sse = rs.evaluate_content()
    
    # 对比两种算法
    print("\n===== Algorithm comparison =====")
    print(f"Collaborative filtering algorithm SSE: {cf_sse:.4f}")
    print(f"Content-based recommendation algorithm SSE: {content_sse:.4f}")
    
    if cf_sse < content_sse:
        print("Collaborative filtering algorithms perform better")
    else:
        print("Content-based recommendation algorithms perform better")