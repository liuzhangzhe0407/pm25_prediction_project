# main.py
import pandas as pd
import numpy as np
import os
import glob
from data_preprocessing import DataPreprocessor
from model_training import ModelTrainer
from model_comparison import ModelComparison

def main():
    """主程序入口"""
    print("PM2.5预测模型对比分析系统")
    print("=" * 50)

    # 创建必要的目录
    os.makedirs('data/raw_data', exist_ok=True)
    os.makedirs('data/processed_data', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    os.makedirs('results', exist_ok=True)

    # 步骤1：数据预处理
    print("\n步骤1：数据预处理")
    preprocessor = DataPreprocessor()

    # 检查预处理数据是否已存在
    processed_path = 'data/processed_data/processed_data.csv'
    if os.path.exists(processed_path):
        print("发现已预处理的数据，直接加载...")
        processed_data = pd.read_csv(processed_path)
    else:
        print("开始预处理数据...")
        processed_data = preprocessor.preprocess_all_data()
        if processed_data is None:
            print("数据预处理失败，请检查数据文件")
            print("需要的数据文件:")
            print("- PM2.5数据: data/raw_data/pm25_*.xlsx")
            print("- 气象数据: data/raw_data/*.nc")
            print("- NDVI数据: data/raw_data/ndvi_*.nc")
            print("- 夜间灯光数据: data/raw_data/nightlight_*.tif")
            return

    # 检查关键列是否存在
    required_columns = ['站点ID', '经度', '纬度', '日期', 'PM2.5', 'nightlight', 'ndvi']
    missing_columns = [col for col in required_columns if col not in processed_data.columns]

    if missing_columns:
        print(f"预处理数据缺少必要列: {missing_columns}")
        return

    print(f"数据预处理成功！共处理 {len(processed_data)} 条记录")

    # 步骤2：模型训练与对比
    print("\n步骤2：模型训练与对比")
    trainer = ModelTrainer()

    # 运行完整分析
    results = trainer.run_full_analysis(processed_data)

    # 步骤3：详细对比分析
    print("\n步骤3：详细对比分析")

    # 从结果中提取变量
    rf_metrics = results['rf_metrics']
    bpnn_metrics = results['bpnn_metrics']
    rf_importance = results['rf_importance']

    # 使用排列重要性计算BP神经网络特征重要性
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import r2_score
    bpnn_model = results['bpnn_model']
    X_test_np = results['X_test'].values
    y_test_np = results['y_test'].values

    # 包装Keras模型以兼容permutation_importance
    class KerasWrapper:
        def __init__(self, model):
            self.model = model
        def fit(self, X, y):
            pass  # 已训练，无需操作
        def predict(self, X):
            return self.model.predict(X, verbose=0).flatten()
        def score(self, X, y):
            y_pred = self.predict(X)
            return r2_score(y, y_pred)

    bpnn_wrapper = KerasWrapper(bpnn_model)
    perm_result = permutation_importance(bpnn_wrapper, X_test_np, y_test_np, n_repeats=10, random_state=42, n_jobs=1)
    bpnn_importance = pd.DataFrame({
        'feature': results['feature_names'],
        'importance': perm_result.importances_mean
    }).sort_values('importance', ascending=False)

    comparator = ModelComparison()

    # 生成对比报告
    report = comparator.generate_report(
        processed_data,
        results['rf_predictions'],
        results['bpnn_predictions'],
        results['y_test'],
        rf_importance,
        bpnn_importance,
        rf_metrics,
        bpnn_metrics
    )

    # 步骤4：结果输出
    print("\n步骤4：结果输出")
    print("\n模型性能对比:")
    print(pd.DataFrame({
        '指标': ['R2', 'RMSE', 'MAE', 'MPE'],
        '随机森林': [rf_metrics['R2'], rf_metrics['RMSE'], rf_metrics['MAE'], rf_metrics['MPE']],
        'BP神经网络': [bpnn_metrics['R2'], bpnn_metrics['RMSE'], bpnn_metrics['MAE'], bpnn_metrics['MPE']]
    }).to_string(index=False))

    print("\n特征重要性Top 5 (随机森林):")
    print(rf_importance.head().to_string(index=False))

    print("\n分析完成！结果已保存至results目录")

if __name__ == "__main__":
    main()