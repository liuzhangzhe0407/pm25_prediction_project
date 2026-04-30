import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import joblib
import os
from datetime import datetime
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping

class ModelTrainer:
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.rf_model = None
        self.rf_metrics = None
        self.rf_importance = None
        self.bpnn_model = None
        self.bpnn_metrics = None
        self.bpnn_history = None

    def train_random_forest(self, X_train, y_train, n_estimators=500, max_depth=50, min_samples_split=10, max_features='sqrt'):
        """训练随机森林模型"""
        print("训练随机森林模型...")

        # 初始化随机森林模型
        self.rf_model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            max_features=max_features,
            random_state=self.random_state,
            n_jobs=-1  # 使用所有可用的CPU核心
        )

        # 训练模型
        self.rf_model.fit(X_train, y_train)
        print("随机森林模型训练完成")

        return self.rf_model

    def evaluate_model(self, model, X_test, y_test):
        """评估模型性能"""
        print("评估模型性能...")

        # 预测
        y_pred = model.predict(X_test)

        # 计算性能指标
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)

        # 计算平均预测误差(MPE) - 使用安全除法避免零值问题
        # 只对非零实际值计算百分比误差
        nonzero_mask = y_test != 0
        if np.any(nonzero_mask):
            mpe = np.mean((y_pred[nonzero_mask] - y_test[nonzero_mask]) / y_test[nonzero_mask]) * 100
        else:
            mpe = np.nan

        metrics = {
            'R2': r2,
            'RMSE': rmse,
            'MAE': mae,
            'MPE': mpe
        }

        print(f"模型性能指标:")
        print(f"R2: {r2:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"MAE: {mae:.4f}")
        print(f"MPE: {mpe:.4f}%")

        return metrics, y_pred

    def get_feature_importance(self, model, feature_names):
        """获取特征重要性"""
        print("获取特征重要性...")

        # 获取特征重要性
        importance = pd.DataFrame({
            'feature': feature_names,
            'importance': model.feature_importances_
        })

        # 按重要性排序
        importance = importance.sort_values('importance', ascending=False)

        print("Top 5 重要特征:")
        print(importance.head().to_string(index=False))

        return importance

    def build_bpnn_model(self, input_dim, learning_rate=0.001, batch_size=128, epochs=200):
        """构建BP神经网络模型"""
        print("构建BP神经网络模型...")

        # 创建模型
        model = keras.Sequential([
            layers.Dense(64, activation='relu', input_shape=(input_dim,)),
            layers.Dense(32, activation='relu'),
            layers.Dense(16, activation='relu'),
            layers.Dense(1)  # 输出层
        ])

        # 编译模型
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
        model.compile(optimizer=optimizer,
                     loss='mean_squared_error',
                     metrics=['mae'])

        print("BP神经网络模型构建完成")
        return model

    def train_bpnn(self, X_train, y_train, X_val, y_val, learning_rate=0.001, batch_size=128, epochs=200):
        """训练BP神经网络模型"""
        print("训练BP神经网络模型...")

        # 构建模型
        model = self.build_bpnn_model(X_train.shape[1], learning_rate, batch_size, epochs)

        # 定义早停回调
        early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

        # 训练模型
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stopping],
            verbose=1
        )

        print("BP神经网络模型训练完成")
        return model, history

    def evaluate_bpnn_model(self, model, X_test, y_test):
        """评估BP神经网络模型"""
        print("评估BP神经网络模型性能...")

        # 预测
        y_pred = model.predict(X_test)

        # 计算性能指标
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)

        # 计算平均预测误差(MPE) - 使用安全除法避免零值问题
        # 只对非零实际值计算百分比误差
        y_pred_flat = y_pred.flatten()
        nonzero_mask = y_test != 0
        if np.any(nonzero_mask):
            mpe = np.mean((y_pred_flat[nonzero_mask] - y_test[nonzero_mask]) / y_test[nonzero_mask]) * 100
        else:
            mpe = np.nan

        metrics = {
            'R2': r2,
            'RMSE': rmse,
            'MAE': mae,
            'MPE': mpe
        }

        print(f"BP神经网络模型性能指标:")
        print(f"R2: {r2:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"MAE: {mae:.4f}")
        print(f"MPE: {mpe:.4f}%")

        return metrics, y_pred

    def run_full_analysis(self, processed_data, test_year=2025):
        """运行完整的分析流程"""
        print("开始完整分析流程...")

        # 准备数据
        X = processed_data.drop(['站点ID', '日期', 'PM2.5'], axis=1)
        y = processed_data['PM2.5']
        feature_names = X.columns.tolist()

        # 时间序列分割 - 使用2021-2024年训练，2025年测试
        date_col = pd.to_datetime(processed_data['日期'])
        train_data = processed_data[date_col.dt.year < test_year]
        test_data = processed_data[date_col.dt.year == test_year]

        X_train = train_data.drop(['站点ID', '日期', 'PM2.5'], axis=1)
        y_train = train_data['PM2.5']
        X_test = test_data.drop(['站点ID', '日期', 'PM2.5'], axis=1)
        y_test = test_data['PM2.5']

        print(f"训练数据: {len(train_data)} 条记录")
        print(f"测试数据: {len(test_data)} 条记录")

        # 训练随机森林模型
        rf_model = self.train_random_forest(X_train, y_train)

        # 评估随机森林模型
        rf_metrics, rf_predictions = self.evaluate_model(rf_model, X_test, y_test)

        # 评估随机森林模型特征重要性
        rf_importance = self.get_feature_importance(rf_model, feature_names)

        # 训练BP神经网络模型
        X_train_bpnn = X_train.values
        y_train_bpnn = y_train.values
        X_test_bpnn = X_test.values
        y_test_bpnn = y_test.values

        # 划分训练集和验证集
        X_train_bpnn, X_val_bpnn, y_train_bpnn, y_val_bpnn = train_test_split(
            X_train_bpnn, y_train_bpnn, test_size=0.2, random_state=self.random_state
        )

        bpnn_model, bpnn_history = self.train_bpnn(
            X_train_bpnn, y_train_bpnn,
            X_val_bpnn, y_val_bpnn,
            learning_rate=0.001,
            batch_size=128,
            epochs=200
        )

        # 评估BP神经网络模型
        bpnn_metrics, bpnn_predictions = self.evaluate_bpnn_model(bpnn_model, X_test_bpnn, y_test_bpnn)

        # 保存模型
        self.save_model(rf_model, 'random_forest')
        self.save_model(bpnn_model, 'bpnn')

        results = {
            'rf_model': rf_model,
            'rf_metrics': rf_metrics,
            'rf_predictions': rf_predictions,
            'rf_importance': rf_importance,
            'bpnn_model': bpnn_model,
            'bpnn_metrics': bpnn_metrics,
            'bpnn_predictions': bpnn_predictions,
            'bpnn_history': bpnn_history,
            'X_test': X_test,
            'y_test': y_test,
            'feature_names': feature_names
        }

        print("完整分析流程完成")
        return results

    def save_model(self, model, model_name):
        """保存模型"""
        os.makedirs('models', exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_path = f'models/{model_name}_{timestamp}.joblib'
        joblib.dump(model, model_path)
        print(f"模型已保存至: {model_path}")
        return model_path

    def load_model(self, model_path):
        """加载模型"""
        self.rf_model = joblib.load(model_path)
        print(f"模型已加载: {model_path}")
        return self.rf_model

# 测试代码
if __name__ == "__main__":
    # 创建测试数据
    np.random.seed(42)
    dates = pd.date_range('2021-01-01', '2025-12-31')
    n_samples = len(dates) * 15  # 15个站点

    # 创建模拟数据
    data = {
        '日期': np.random.choice(dates, n_samples),
        '站点ID': np.random.randint(1, 16, n_samples),
        '经度': np.random.uniform(116.2, 116.6, n_samples),
        '纬度': np.random.uniform(39.8, 40.1, n_samples),
        'PM2.5': np.random.normal(50, 20, n_samples),
        '温度': np.random.normal(15, 10, n_samples),
        '湿度': np.random.uniform(30, 90, n_samples),
        '风速': np.random.uniform(0, 10, n_samples),
        '气压': np.random.uniform(990, 1030, n_samples),
        '降水': np.random.uniform(0, 20, n_samples)
    }

    processed_data = pd.DataFrame(data)

    # 训练模型
    trainer = ModelTrainer()
    results = trainer.run_full_analysis(processed_data)

    print("\n模型训练和评估完成")