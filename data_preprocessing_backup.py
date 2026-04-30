# data_preprocessing.py
import pandas as pd
import numpy as np
import xarray as xr
from scipy.interpolate import griddata
from tqdm import tqdm
import os
import rasterio
from rasterio.transform import rowcol
from rasterio.warp import reproject, Resampling
import glob

class DataPreprocessor:
    def __init__(self, data_dir='data'):
        self.data_dir = data_dir
        self.raw_data_dir = os.path.join(data_dir, 'raw_data')
        self.processed_data_dir = os.path.join(data_dir, 'processed_data')

    def load_pm25_files(self, file_pattern):
        """加载多个PM2.5数据文件"""
        print("正在加载PM2.5数据文件...")
        pm25_files = glob.glob(file_pattern)

        if not pm25_files:
            print(f"未找到匹配的PM2.5文件: {file_pattern}")
            return None

        all_data = []
        for file in pm25_files:
            try:
                df = pd.read_excel(file)
                # 检查必要列
                required_columns = ['站点ID', '经度', '纬度', '日期', 'PM2.5']
                if not all(col in df.columns for col in required_columns):
                    print(f"文件 {file} 缺少必要列，跳过")
                    continue

                all_data.append(df)
                print(f"成功加载: {file}")
            except Exception as e:
                print(f"加载文件 {file} 失败: {e}")

        if not all_data:
            print("没有有效的PM2.5数据文件")
            return None

        return pd.concat(all_data, ignore_index=True)

    def load_meteorological_data(self, file_pattern):
        """加载多个气象数据文件（支持netCDF和grib格式）"""
        print("正在加载气象数据文件...")
        meteo_files = glob.glob(file_pattern)

        if not meteo_files:
            print(f"未找到匹配的气象数据文件: {file_pattern}")
            return None

        all_data = []
        for file in meteo_files:
            try:
                # 检测文件格式并使用相应的方法打开
                if file.endswith('.grib') or file.endswith('.grib2'):
                    # 使用cfgrib打开grib文件
                    ds = xr.open_dataset(file, engine='cfgrib')
                else:
                    # 使用xarray默认方法打开netCDF文件
                    ds = xr.open_dataset(file)

                # 提取所有变量（用户提到是一众数据）
                for var in ds.variables:
                    if var not in ['time', 'lat', 'lon']:  # 跳过坐标变量
                        var_data = ds[var].to_dataframe().reset_index()
                        var_data['variable'] = var
                        all_data.append(var_data)
                print(f"成功加载: {file}")
            except Exception as e:
                print(f"加载文件 {file} 失败: {e}")
                print(f"错误详情: {str(e)}")

        if not all_data:
            print("没有有效的气象数据文件")
            return None

        return pd.concat(all_data, ignore_index=True)

    def load_ndvi_data(self, file_pattern):
        """加载归一化植被指数(NDVI)数据（netCDF格式）"""
        print("正在加载NDVI数据...")
        ndvi_files = glob.glob(file_pattern)

        if not ndvi_files:
            print(f"未找到匹配的NDVI文件: {file_pattern}")
            return None, None, None

        # 假设使用第一个文件
        file = ndvi_files[0]
        try:
            with rasterio.open(file) as src:
                data = src.read(1)
                transform = src.transform
                crs = src.crs
            print(f"成功加载NDVI数据: {file}")
            return data, transform, crs
        except Exception as e:
            print(f"加载NDVI文件 {file} 失败: {e}")
            return None, None, None

    def load_nightlight_data(self, file_pattern):
        """加载夜间灯光数据（geotiff格式）"""
        print("正在加载夜间灯光数据...")
        nightlight_files = glob.glob(file_pattern)

        if not nightlight_files:
            print(f"未找到匹配的夜间灯光文件: {file_pattern}")
            return None, None, None

        # 假设使用第一个文件
        file = nightlight_files[0]
        try:
            with rasterio.open(file) as src:
                data = src.read(1)
                transform = src.transform
                crs = src.crs
            print(f"成功加载夜间灯光数据: {file}")
            return data, transform, crs
        except Exception as e:
            print(f"加载夜间灯光文件 {file} 失败: {e}")
            return None, None, None

    def process_station_locations(self, pm25_data):
        """处理站点地理位置信息"""
        print("处理站点地理位置...")
        stations = pm25_data[['站点ID', '经度', '纬度']].drop_duplicates()
        return stations

    def extract_spatial_data(self, grid_data, station_locations):
        """从grid数据中提取对应站点的值"""
        print("从气象grid数据中提取站点值...")
        extracted_data = []

        for _, row in tqdm(station_locations.iterrows(), total=len(station_locations)):
            lon, lat = row['经度'], row['纬度']
            try:
                # 使用xarray的interp方法进行插值
                point_data = grid_data.interp(lon=lon, lat=lat, method='linear', assume_sorted=False)
                extracted_data.append(point_data.to_dataframe().reset_index())
            except Exception as e:
                print(f"站点 {row['站点ID']} 插值失败: {e}")
                extracted_data.append(pd.DataFrame())

        # 合并所有站点的数据
        if extracted_data:
            result = pd.concat(extracted_data, ignore_index=True)
            return result
        return pd.DataFrame()

    def extract_nightlight_for_stations(self, nightlight_data, transform, station_locations):
        """从geotiff中提取各站点的灯光值"""
        print("从夜间灯光数据中提取站点值...")
        extracted_values = []

        for _, row in tqdm(station_locations.iterrows(), total=len(station_locations)):
            lon, lat = row['经度'], row['纬度']
            try:
                row_idx, col_idx = rowcol(transform, lon, lat)
                # 确保索引在有效范围内
                if (0 <= row_idx < nightlight_data.shape[0] and
                    0 <= col_idx < nightlight_data.shape[1]):
                    value = nightlight_data[int(row_idx), int(col_idx)]
                    extracted_values.append(value)
                else:
                    extracted_values.append(np.nan)
            except Exception as e:
                print(f"站点 {row['站点ID']} 灯光值提取失败: {e}")
                extracted_values.append(np.nan)

        return extracted_values

    def calculate_cloud_water_content(self, meteorological_data):
        """计算总柱云液态水(CCLW)和总柱云冰水(CCIW)"""
        print("计算云水含量...")

        # 检查是否包含必要的云水变量
        required_vars = ['tciw', 'tclw']  # 总柱云冰水、总柱云液态水
        if not all(var in meteorological_data['variable'].values for var in required_vars):
            print("缺少云水含量数据，跳过云水含量计算")
            return None, None

        # 提取云水数据
        cloud_data = meteorological_data[meteorological_data['variable'].isin(required_vars)].copy()

        # 检查是否包含气压层信息
        if 'level' not in cloud_data.columns:
            print("云水数据缺少气压层信息，无法进行垂直积分")
            return None, None

        # 获取所有气压层
        pressure_levels = sorted(cloud_data['level'].unique(), reverse=True)  # 从高到低排序

        # 确保有足够的气压层
        if len(pressure_levels) < 4:
            print(f"云水数据只有 {len(pressure_levels)} 个气压层，需要至少4个层进行计算")
            return None, None

        # 选择前4个气压层（1000, 850, 700, 500 hPa）
        selected_levels = pressure_levels[:4]

        # 筛选数据
        selected_data = cloud_data[cloud_data['level'].isin(selected_levels)].copy()

        # 确保数据按气压层排序
        selected_data = selected_data.sort_values(['time', 'lat', 'lon', 'level'])

        # 计算气压差（hPa → Pa）
        g = 9.8  # 重力加速度 m/s²
        pressure_pa = np.array(selected_levels) * 100  # 转换为Pa

        # 计算每个层的厚度dp（梯形法则）
        dp = np.zeros_like(pressure_pa)
        # 中间层：取上下两层的气压差平均值
        dp[1:-1] = (np.abs(pressure_pa[:-2] - pressure_pa[1:-1]) +
                   np.abs(pressure_pa[1:-1] - pressure_pa[2:])) / 2
        # 首尾层：取相邻层的差
        dp[0] = np.abs(pressure_pa[0] - pressure_pa[1])
        dp[-1] = np.abs(pressure_pa[-2] - pressure_pa[-1])

        # 为每个数据点计算云水含量
        results = []
        for (time, lat, lon), group in selected_data.groupby(['time', 'lat', 'lon']):
            # 获取该点的云水数据
            tclw_data = group[group['variable'] == 'tclw']['value'].values
            tciw_data = group[group['variable'] == 'tciw']['value'].values

            if len(tclw_data) == 0 or len(tciw_data) == 0:
                continue

            # 计算积分
            cclw = - (1 / g) * np.sum(tclw_data * dp)
            cciw = - (1 / g) * np.sum(tciw_data * dp)

            results.append({
                'time': time,
                'lat': lat,
                'lon': lon,
                'cclw': cclw,
                'cciw': cciw
            })

        if not results:
            print("没有有效的云水含量计算结果")
            return None, None

        # 转换为DataFrame
        result_df = pd.DataFrame(results)

        return result_df['cclw'].mean(), result_df['cciw'].mean()

    def create_features(self, meteorological_data):
        """创建衍生气象特征"""
        print("创建衍生气象特征...")

        # 首先确保数据格式正确
        if 'variable' not in meteorological_data.columns:
            print("气象数据缺少variable列，无法创建特征")
            return meteorological_data

        # 按变量分组处理
        features_list = []

        for variable, group in meteorological_data.groupby('variable'):
            if variable == 'u10':  # 风速U分量
                features_list.append(group)
            elif variable == 'v10':  # 风速V分量
                features_list.append(group)
            elif variable == 'r':  # 相对湿度
                features_list.append(group)
            elif variable == 't2m':  # 2米温度
                features_list.append(group)
            elif variable == 'tp':  # 总降水量
                features_list.append(group)
            elif variable == 'sp':  # 地表气压
                features_list.append(group)
            # 可以添加更多气象变量的处理

        # 合并所有特征
        if features_list:
            meteorological_data = pd.concat(features_list, ignore_index=True)

        # 风速合成：sqrt(U² + V²)
        if 'u10' in meteorological_data['variable'].values and 'v10' in meteorological_data['variable'].values:
            u_data = meteorological_data[meteorological_data['variable'] == 'u10']
            v_data = meteorological_data[meteorological_data['variable'] == 'v10']

            # 合并风速数据
            wind_data = pd.merge(u_data, v_data, on=['time', 'lat', 'lon'], suffixes=('_u', '_v'))
            wind_data['wind_speed'] = np.sqrt(wind_data['value_u']**2 + wind_data['value_v']**2)
            wind_data['variable'] = 'wind_speed'
            wind_data = wind_data.rename(columns={'value_u': 'value'})
            features_list.append(wind_data[['time', 'lat', 'lon', 'variable', 'value']])

        # 湿度指数：相对湿度 × 温度
        if 'r' in meteorological_data['variable'].values and 't2m' in meteorological_data['variable'].values:
            humidity_data = meteorological_data[meteorological_data['variable'] == 'r']
            temp_data = meteorological_data[meteorological_data['variable'] == 't2m']

            humidity_index = pd.merge(humidity_data, temp_data, on=['time', 'lat', 'lon'], suffixes=('_r', '_t2m'))
            humidity_index['humidity_index'] = humidity_index['value_r'] * humidity_index['value_t2m']
            humidity_index['variable'] = 'humidity_index'
            humidity_index = humidity_index.rename(columns={'value_r': 'value'})
            features_list.append(humidity_index[['time', 'lat', 'lon', 'variable', 'value']])

        # 降水强度：总降水量/24小时
        if 'tp' in meteorological_data['variable'].values:
            tp_data = meteorological_data[meteorological_data['variable'] == 'tp']
            tp_data['precipitation_intensity'] = tp_data['value'] / 24
            tp_data['variable'] = 'precipitation_intensity'
            tp_data = tp_data.rename(columns={'value': 'value_original'})
            features_list.append(tp_data[['time', 'lat', 'lon', 'variable', 'precipitation_intensity']])

        # 气压温度指数
        if 'sp' in meteorological_data['variable'].values and 't2m' in meteorological_data['variable'].values:
            pressure_data = meteorological_data[meteorological_data['variable'] == 'sp']
            temp_data = meteorological_data[meteorological_data['variable'] == 't2m']

            pressure_temp = pd.merge(pressure_data, temp_data, on=['time', 'lat', 'lon'], suffixes=('_sp', '_t2m'))
            pressure_temp['pressure_temp_index'] = pressure_temp['value_sp'] / pressure_temp['value_t2m']
            pressure_temp['variable'] = 'pressure_temp_index'
            pressure_temp = pressure_temp.rename(columns={'value_sp': 'value'})
            features_list.append(pressure_temp[['time', 'lat', 'lon', 'variable', 'value']])

        # 云水含量指数 - 现在使用新的计算方法
        try:
            cclw, cciw = self.calculate_cloud_water_content(meteorological_data)
            if cclw is not None and cciw is not None:
                # 创建云水含量特征
                cloud_water_data = meteorological_data[['time', 'lat', 'lon']].drop_duplicates()
                cloud_water_data['cclw'] = cclw
                cloud_water_data['cciw'] = cciw
                cloud_water_data['variable'] = 'cloud_water'
                cloud_water_data = cloud_water_data.rename(columns={'cclw': 'value'})
                features_list.append(cloud_water_data[['time', 'lat', 'lon', 'variable', 'value']])
                print("成功计算云水含量特征")
            else:
                print("云水含量计算失败，跳过该特征")
        except Exception as e:
            print(f"云水含量计算出错: {e}")
            print("跳过云水含量特征")

        # 合并所有特征
        if features_list:
            meteorological_data = pd.concat(features_list, ignore_index=True)

        return meteorological_data

    def preprocess_all_data(self):
        """完整的数据预处理流程"""
        print("开始数据预处理...")

        # 加载数据
        pm25_pattern = os.path.join(self.raw_data_dir, 'pm25_*.xlsx')
        meteo_pattern = os.path.join(self.raw_data_dir, '*.nc')
        ndvi_pattern = os.path.join(self.raw_data_dir, 'ndvi_*.nc')
        nightlight_pattern = os.path.join(self.raw_data_dir, 'nightlight_*.tif')

        pm25_data = self.load_pm25_files(pm25_pattern)
        meteo_data = self.load_meteorological_data(meteo_pattern)
        ndvi_data, ndvi_transform, ndvi_crs = self.load_ndvi_data(ndvi_pattern)
        nightlight_data, nightlight_transform, nightlight_crs = self.load_nightlight_data(nightlight_pattern)

        if pm25_data is None or meteo_data is None:
            print("数据加载失败，请检查文件路径和格式")
            return None

        # 处理站点位置
        stations = self.process_station_locations(pm25_data)

        # 从气象grid提取站点数据
        meteo_stations = self.extract_spatial_data(meteo_data, stations)

        # 从夜间灯光提取站点数据
        nightlight_values = self.extract_nightlight_for_stations(
            nightlight_data, nightlight_transform, stations
        )

        # 从NDVI提取站点数据
        ndvi_values = self.extract_nightlight_for_stations(
            ndvi_data, ndvi_transform, stations
        )

        # 创建气象特征
        meteo_features = self.create_features(meteo_stations)

        # 整合所有数据
        final_data = pd.merge(
            pm25_data,
            meteo_features,
            on=['time', 'lat', 'lon'],
            how='left'
        )

        # 添加夜间灯光值和NDVI值
        final_data['nightlight'] = nightlight_values
        final_data['ndvi'] = ndvi_values

        # 重命名列以匹配原始数据
        final_data = final_data.rename(columns={
            'time': '日期',
            'lat': '纬度',
            'lon': '经度',
            'value': 'meteorological_value'
        })

        # 处理缺失值
        final_data = final_data.dropna(subset=['PM2.5'])
        final_data = final_data.fillna(final_data.mean())

        # 保存处理后的数据
        output_path = os.path.join(self.processed_data_dir, 'processed_data.csv')
        final_data.to_csv(output_path, index=False)
        print(f"预处理完成，数据已保存至: {output_path}")

        return final_data

# 测试数据预处理类
if __name__ == "__main__":
    preprocessor = DataPreprocessor()
    processed_data = preprocessor.preprocess_all_data()
    if processed_data is not None:
        print(f"预处理完成！共处理 {len(processed_data)} 条记录")
        print("数据预览:")
        print(processed_data.head())
    else:
        print("数据预处理失败")