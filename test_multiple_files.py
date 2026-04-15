# test_multiple_files.py
import pandas as pd
import numpy as np
import os
import glob
from data_preprocessing import DataPreprocessor

print("多文件数据加载测试脚本运行中...")

def create_mock_pm25_files():
    """创建多个模拟PM2.5数据文件"""
    print("创建模拟PM2.5数据文件...")

    stations = ['A', 'B', 'C', 'D', 'E']
    dates = pd.date_range('2021-01-01', '2021-01-05')

    for station in stations:
        data = []
        for date in dates:
            data.append({
                '站点ID': station,
                '经度': 116.3 + np.random.uniform(-0.2, 0.2),
                '纬度': 39.9 + np.random.uniform(-0.1, 0.1),
                '日期': date,
                'PM2.5': np.random.uniform(20, 150)
            })

        df = pd.DataFrame(data)
        filename = f'data/raw_data/pm25_{station}.xlsx'
        df.to_excel(filename, index=False)
        print(f"创建: {filename}")

def create_mock_meteorological_files():
    """创建多个模拟气象数据文件"""
    print("创建模拟气象数据文件...")

    # 创建不同的气象变量文件
    variables = ['u10', 'v10', 'r', 't2m', 'tp', 'sp', 'tciw', 'tclw']
    dates = pd.date_range('2021-01-01', '2021-01-05')
    lats = np.linspace(39.8, 40.1, 10)
    lons = np.linspace(116.2, 116.6, 10)

    for var in variables:
        data = []
        for date in dates:
            for lat in lats:
                for lon in lons:
                    data.append({
                        'time': date,
                        'lat': lat,
                        'lon': lon,
                        'value': np.random.uniform(0, 100) if var != 't2m' else np.random.uniform(270, 310)
                    })

        df = pd.DataFrame(data)
        filename = f'data/raw_data/meteo_{var}.nc'
        # 这里简化处理，实际应该创建真实的netCDF文件
        # 在实际环境中，需要使用xarray创建netCDF文件
        print(f"模拟创建: {filename} (实际应用中需要真实netCDF文件)")

def create_mock_ndvi_file():
    """创建模拟NDVI数据文件"""
    print("创建模拟NDVI数据文件...")
    # 创建模拟的geotiff文件
    print("模拟创建: data/raw_data/ndvi_2021.nc (实际应用中需要真实netCDF文件)")

def create_mock_nightlight_file():
    """创建模拟夜间灯光数据文件"""
    print("创建模拟夜间灯光数据文件...")
    # 创建模拟的geotiff文件
    print("模拟创建: data/raw_data/nightlight_2021.tif (实际应用中需要真实geotiff文件)")

def test_multiple_file_loading():
    """测试多文件数据加载"""
    print("\n测试多文件数据加载...")

    try:
        # 创建模拟数据文件
        create_mock_pm25_files()
        create_mock_meteorological_files()
        create_mock_ndvi_file()
        create_mock_nightlight_file()

        # 运行预处理
        preprocessor = DataPreprocessor()
        processed_data = preprocessor.preprocess_all_data()

        if processed_data is not None:
            print(f"多文件数据预处理成功！处理了 {len(processed_data)} 条记录")
            print("数据预览:")
            print(processed_data.head())
            print("\n数据列名:")
            print(processed_data.columns.tolist())
            return True
        else:
            print("多文件数据预处理失败")
            return False

    except Exception as e:
        print(f"多文件数据加载测试失败: {e}")
        return False

def test_data_integration():
    """测试数据整合"""
    print("\n测试数据整合...")

    try:
        # 加载预处理后的数据
        processed_data = pd.read_csv('data/processed_data/processed_data.csv')

        # 检查关键列是否存在
        required_columns = ['站点ID', '经度', '纬度', '日期', 'PM2.5', 'nightlight', 'ndvi']
        missing_columns = [col for col in required_columns if col not in processed_data.columns]

        if missing_columns:
            print(f"缺少必要列: {missing_columns}")
            return False

        print("数据整合成功！")
        print("包含的气象特征:")
        meteo_cols = [col for col in processed_data.columns if col not in required_columns and col != 'meteorological_value']
        print(meteo_cols)

        return True

    except Exception as e:
        print(f"数据整合测试失败: {e}")
        return False

if __name__ == "__main__":
    print("开始多文件数据加载测试...")

    # 测试多文件加载
    loading_success = test_multiple_file_loading()

    # 测试数据整合（如果加载成功）
    if loading_success:
        integration_success = test_data_integration()

    print("\n测试完成！")