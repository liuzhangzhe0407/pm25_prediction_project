# test_script.py
import pandas as pd
import numpy as np

print("测试脚本运行中...")

# 创建模拟数据用于测试
def create_mock_data():
    """创建模拟数据用于测试"""
    print("创建模拟数据...")

    # 模拟PM2.5数据
    stations = ['A', 'B', 'C', 'D', 'E']
    dates = pd.date_range('2021-01-01', '2021-01-05')

    data = []
    for station in stations:
        for date in dates:
            data.append({
                '站点ID': station,
                '经度': 116.3 + np.random.uniform(-0.2, 0.2),
                '纬度': 39.9 + np.random.uniform(-0.1, 0.1),
                '日期': date,
                'PM2.5': np.random.uniform(20, 150)
            })

    return pd.DataFrame(data)

# 创建模拟气象特征
def create_mock_meteorological_features(n_samples):
    """创建模拟气象特征"""
    print("创建模拟气象特征...")

    features = {
        'blh': np.random.uniform(500, 2000, n_samples),
        'r': np.random.uniform(30, 90, n_samples),
        'u10': np.random.uniform(-5, 5, n_samples),
        'v10': np.random.uniform(-5, 5, n_samples),
        'tp': np.random.uniform(0, 10, n_samples),
        't2m': np.random.uniform(270, 310, n_samples),
        'sp': np.random.uniform(980, 1020, n_samples),
        'tciw': np.random.uniform(0, 1, n_samples),
        'tclw': np.random.uniform(0, 2, n_samples)
    }

    return pd.DataFrame(features)

# 测试数据预处理
def test_data_preprocessing():
    """测试数据预处理模块"""
    print("\n测试数据预处理模块...")

    try:
        from data_preprocessing import DataPreprocessor

        # 创建模拟数据
        mock_pm25 = create_mock_data()
        mock_meteo = create_mock_meteorological_features(len(mock_pm25))

        # 保存模拟数据用于测试
        mock_pm25.to_excel('data/raw_data/pm25.xlsx', index=False)
        mock_meteo.to_csv('data/raw_data/mock_meteo.csv', index=False)

        # 创建模拟夜间灯光数据
        np.savetxt('data/raw_data/mock_nightlight.tif', np.random.uniform(0, 100, (100, 100)), fmt='%.2f')

        # 运行预处理
        preprocessor = DataPreprocessor()
        processed_data = preprocessor.preprocess_all_data()

        if processed_data is not None:
            print(f"数据预处理成功！处理了 {len(processed_data)} 条记录")
            print("数据预览:")
            print(processed_data.head())
            return True
        else:
            print("数据预处理失败")
            return False

    except Exception as e:
        print(f"数据预处理测试失败: {e}")
        return False

# 测试模型训练
def test_model_training():
    """测试模型训练模块"""
    print("\n测试模型训练模块...")

    try:
        from model_training import ModelTrainer

        # 加载模拟数据
        processed_data = pd.read_csv('data/processed_data/processed_data.csv')

        # 运行模型训练
        trainer = ModelTrainer()
        results = trainer.run_full_analysis(processed_data)

        print("模型训练测试完成！")
        return True

    except Exception as e:
        print(f"模型训练测试失败: {e}")
        return False

if __name__ == "__main__":
    print("开始测试...")

    # 测试数据预处理
    preprocessing_success = test_data_preprocessing()

    # 测试模型训练（如果预处理成功）
    if preprocessing_success:
        model_training_success = test_model_training()

    print("\n测试完成！")