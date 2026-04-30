# data_preprocessing.py
import pandas as pd
import numpy as np
import xarray as xr
from scipy.interpolate import griddata
from tqdm import tqdm
import os
import rasterio
from rasterio.transform import rowcol
from rasterio.warp import reproject, Resampling, calculate_default_transform
from rasterio.crs import CRS
import glob
import re
import warnings

class DataPreprocessor:
    def __init__(self, data_dir='data'):
        self.data_dir = data_dir
        self.raw_data_dir = os.path.join(data_dir, 'raw_data')
        self.processed_data_dir = os.path.join(data_dir, 'processed_data')

        # 定义目标网格分辨率（度）
        self.target_resolution = 0.01  # 约1km

    def create_target_grid(self, min_lon, max_lon, min_lat, max_lat, resolution=None):
        """创建目标网格"""
        if resolution is None:
            resolution = self.target_resolution

        lon_arr = np.arange(min_lon, max_lon + resolution, resolution)
        lat_arr = np.arange(min_lat, max_lat + resolution, resolution)
        return lon_arr, lat_arr

    def resample_xarray_to_grid(self, ds, target_lons, target_lats, lon_coord='longitude', lat_coord='latitude'):
        """使用双线性插值将xarray数据重采样到目标网格"""
        print(f"  重采样到目标网格: {len(target_lons)}x{len(target_lats)}...")

        try:
            # 使用xarray的interp方法进行双线性插值
            resampled = ds.interp(
                {lon_coord: target_lons, lat_coord: target_lats},
                method='linear',
                kwargs={'fill_value': None}
            )
            print(f"  重采样完成")
            return resampled
        except Exception as e:
            print(f"  重采样失败: {e}")
            return ds

    def resample_raster_to_grid(self, data, src_transform, target_lons, target_lats):
        """使用双线性插值将栅格数据重采样到目标网格"""
        from rasterio.transform import from_bounds

        height = len(target_lats)
        width = len(target_lons)

        # 创建目标transform
        dst_transform = from_bounds(
            target_lons.min(), target_lats.min(),
            target_lons.max(), target_lats.max(),
            width, height
        )

        # 创建输出数组
        dst_data = np.empty((height, width), dtype=data.dtype)

        try:
            reproject(
                source=data,
                destination=dst_data,
                src_transform=src_transform,
                src_crs=CRS.from_epsg(4326),
                dst_transform=dst_transform,
                dst_crs=CRS.from_epsg(4326),
                resampling=Resampling.bilinear
            )
            print(f"  栅格重采样完成: {dst_data.shape}")
            return dst_data, dst_transform
        except Exception as e:
            print(f"  栅格重采样失败: {e}")
            return data, src_transform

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

    def load_meteorological_data_optimized(self, file_pattern):
        """优化版本：加载气象数据并保持为xarray格式以减少内存使用"""
        print("正在加载气象数据文件...")
        meteo_files = glob.glob(file_pattern)

        if not meteo_files:
            print(f"未找到匹配的气象数据文件: {file_pattern}")
            return None

        # 合并所有文件为一个xarray Dataset
        try:
            # 逐个加载文件（避免dask依赖问题）
            datasets = []
            for file in meteo_files:
                filename = os.path.basename(file).lower()

                # 跳过NDVI文件
                if 'ndvi' in filename:
                    print(f"跳过NDVI文件: {file}")
                    continue

                print(f"加载气象文件: {file}")
                if file.endswith('.grib') or file.endswith('.grib2'):
                    # 尝试使用cfgrib
                    try:
                        ds_temp = xr.open_dataset(file, engine='cfgrib')
                    except:
                        # 如果cfgrib失败，跳过这个文件
                        print(f"跳过grib文件（需要ecCodes）: {file}")
                        continue
                else:
                    # 使用xarray默认方法打开netCDF文件
                    ds_temp = xr.open_dataset(file)

                datasets.append(ds_temp)

            if not datasets:
                print("没有成功加载任何气象数据文件")
                return None

            # 合并数据集
            ds = xr.concat(datasets, dim='time')

            print(f"成功加载气象数据，包含 {len(meteo_files)} 个文件")
            return ds

        except Exception as e:
            print(f"加载气象数据失败: {e}")
            # 回退到原始方法
            return self.load_meteorological_data(file_pattern)

    def load_meteorological_data(self, file_pattern):
        """原始版本：加载多个气象数据文件（支持netCDF和grib格式）"""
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
            # 先尝试使用xarray加载netCDF文件
            ds = xr.open_dataset(file)
            print(f"  NDVI文件变量: {list(ds.data_vars.keys())}")
            print(f"  NDVI文件坐标: {list(ds.coords.keys())}")

            # 尝试获取NDVI变量
            var_name = None
            for var in ds.data_vars:
                if 'ndvi' in var.lower() or 'NDVI' in var:
                    var_name = var
                    break

            if not var_name:
                var_name = list(ds.data_vars)[0]  # 使用第一个变量

            print(f"  使用变量: {var_name}")

            # 获取数据并转换为numpy数组
            data = ds[var_name].values

            # 检查数据形状 - 处理3维数据 (time, lat, lon)
            print(f"  数据形状: {data.shape}")
            if len(data.shape) == 3:
                # 去掉时间维度（假设只有1个时间步）
                data = data[0, :, :]
                print(f"  处理后形状: {data.shape}")

            # 获取坐标信息
            if 'latitude' in ds.coords and 'longitude' in ds.coords:
                # 计算地理变换
                lon_min, lon_max = ds.longitude.min().values, ds.longitude.max().values
                lat_min, lat_max = ds.latitude.min().values, ds.latitude.max().values
                width, height = data.shape[2], data.shape[1]

                transform = rasterio.transform.from_bounds(
                    lon_min, lat_min,
                    lon_max, lat_max,
                    width, height
                )
            else:
                # 如果没有地理坐标，创建简单的变换
                transform = rasterio.transform.from_origin(0, 0, 1, 1)

            crs = None  # NDVI数据可能没有CRS

            print(f"成功加载NDVI数据: {file}")
            return data, transform, crs
        except Exception as e:
            print(f"加载NDVI文件 {file} 失败: {e}")
            # 尝试使用rasterio作为后备方案
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    with rasterio.open(file) as src:
                        data = src.read(1)
                        transform = src.transform
                        crs = src.crs
                print(f"使用rasterio成功加载NDVI数据: {file}")
                return data, transform, crs
            except Exception as e2:
                print(f"使用rasterio也失败: {e2}")
                return None, None, None

    def load_nightlight_data(self, file_pattern):
        """加载夜间灯光数据（支持gz格式）"""
        print("正在加载夜间灯光数据...")
        nightlight_files = glob.glob(file_pattern)

        # 尝试其他可能的文件模式（gz格式）
        if not nightlight_files:
            # 尝试gz格式
            gz_pattern = file_pattern.replace('*.tif', '*.gz').replace('nightlight_*.tif', 'nightlight_*.gz')
            nightlight_files = glob.glob(gz_pattern)

            if not nightlight_files:
                # 尝试其他可能的模式
                patterns = [
                    file_pattern,
                    file_pattern.replace('nightlight', 'light'),
                    file_pattern.replace('nightlight_*.tif', 'nightlight_*.gz'),
                    file_pattern.replace('nightlight_*.tif', 'light_*.gz'),
                    file_pattern.replace('nightlight_*.tif', '*_light*.gz')
                ]

                for pattern in patterns:
                    files = glob.glob(pattern)
                    if files:
                        nightlight_files = files
                        break

        if not nightlight_files:
            print(f"未找到匹配的夜间灯光文件: {file_pattern}")
            return None, None, None

        # 假设使用第一个文件
        file = nightlight_files[0]
        print(f"尝试加载夜间灯光文件: {file}")

        try:
            # 如果是gz文件，先解压
            if file.endswith('.gz'):
                import gzip
                import tempfile
                import shutil

                # 创建临时文件
                with tempfile.NamedTemporaryFile(suffix='.tif', delete=False) as tmp:
                    with gzip.open(file, 'rb') as f_in:
                        shutil.copyfileobj(f_in, tmp)
                    tmp_path = tmp.name

                # 从临时文件读取
                try:
                    with rasterio.open(tmp_path) as src:
                        data = src.read(1)
                        transform = src.transform
                        crs = src.crs
                    print(f"成功加载夜间灯光数据: {file}")
                    os.unlink(tmp_path)  # 删除临时文件
                    return data, transform, crs
                except Exception as e:
                    os.unlink(tmp_path)
                    raise e
            else:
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

        # 复制数据以避免修改原始数据
        stations = pm25_data[['站点ID', '经度', '纬度']].copy()

        # 清理站点ID
        stations['站点ID'] = stations['站点ID'].str.strip()

        # 验证坐标范围
        print("验证坐标范围...")

        # 检查并过滤异常坐标
        valid_mask = (
            (stations['经度'] >= -180) & (stations['经度'] <= 180) &
            (stations['纬度'] >= -90) & (stations['纬度'] <= 90)
        )

        invalid_count = (~valid_mask).sum()
        if invalid_count > 0:
            print(f"发现 {invalid_count} 个异常坐标，已过滤")
            print(f"异常坐标范围: 经度 [{stations[~valid_mask]['经度'].min():.2f} ~ {stations[~valid_mask]['经度'].max():.2f}], 纬度 [{stations[~valid_mask]['纬度'].min():.2f} ~ {stations[~valid_mask]['纬度'].max():.2f}]")
            stations = stations[valid_mask]

        # 去除重复站点
        stations = stations.drop_duplicates(subset=['站点ID', '经度', '纬度'])

        print(f"有效站点数量: {len(stations)}")
        if len(stations) > 0:
            print(f"经度范围: {stations['经度'].min():.4f} ~ {stations['经度'].max():.4f}")
            print(f"纬度范围: {stations['纬度'].min():.4f} ~ {stations['纬度'].max():.4f}")

        return stations

    def extract_spatial_data_optimized(self, grid_data, station_locations):
        """优化版本：一次性提取所有站点的气象数据，避免逐站循环"""
        print("从气象grid数据中提取站点值（向量化版本）...")

        try:
            # 确保station_locations是DataFrame且包含所需列
            if not isinstance(station_locations, pd.DataFrame):
                station_locations = pd.DataFrame(station_locations)

            # 提取站点坐标
            lons = station_locations['经度'].values
            lats = station_locations['纬度'].values
            station_ids = station_locations.get('站点ID', range(len(station_locations))).values

            # 一次性对所有站点进行插值
            print(f"正在为 {len(station_locations)} 个站点提取数据...")

            # 使用xarray的向量化插值
            interpolated = grid_data.interp(
                lon=('station', lons),
                lat=('station', lats),
                method='linear',
                assume_sorted=False
            )

            # 转换为DataFrame
            result = interpolated.to_dataframe().reset_index()

            # 添加站点ID
            result['station_id'] = station_ids

            # 重命名列以匹配原始格式
            result = result.rename(columns={
                'lon': 'lon_grid',
                'lat': 'lat_grid'
            })

            # 按站点ID和时间排序
            result = result.sort_values(['station_id', 'time'])

            print(f"成功提取 {len(result)} 条记录")
            return result

        except Exception as e:
            print(f"向量化提取失败，回退到原始方法: {e}")
            return self.extract_spatial_data(grid_data, station_locations)

    def extract_spatial_data(self, grid_data, station_locations):
        """原始版本：从grid数据中提取对应站点的值"""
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

        if nightlight_data is None or transform is None:
            print("夜间灯光数据或transform为空，返回NaN")
            return [np.nan] * len(station_locations)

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

    def extract_spatial_data_xarray(self, grid_data, station_locations):
        """使用xarray从grid数据中提取对应站点的值 - 逐站点处理"""
        print("使用xarray从气象grid数据中提取站点值...")

        try:
            # 确保station_locations是DataFrame
            if not isinstance(station_locations, pd.DataFrame):
                station_locations = pd.DataFrame(station_locations)

            print(f"为 {len(station_locations)} 个站点提取数据...")

            # 检查坐标名称
            lon_coord = 'lon' if 'lon' in grid_data.coords else 'longitude'
            lat_coord = 'lat' if 'lat' in grid_data.coords else 'latitude'

            print(f"使用坐标系统: {lat_coord}, {lon_coord}")

            # 获取所有变量名
            variables = [var for var in grid_data.data_vars if var not in [lon_coord, lat_coord, 'time', 'valid_time', 'step', 'number']]
            print(f"发现 {len(variables)} 个气象变量: {variables}")

            # 逐站点提取数据
            all_results = []
            for idx, row in tqdm(station_locations.iterrows(), total=len(station_locations), desc="提取站点数据"):
                lon = row['经度']
                lat = row['纬度']
                site_id = row['站点ID']

                for var in variables:
                    try:
                        var_data = grid_data[var]

                        # 逐点插值
                        point_data = var_data.interp(
                            **{lon_coord: lon, lat_coord: lat},
                            method='nearest'
                        )

                        # 转换为DataFrame
                        df = point_data.to_dataframe().reset_index()
                        df['站点ID'] = site_id
                        df['variable'] = var
                        all_results.append(df)

                    except Exception as e:
                        print(f"  站点 {site_id} 变量 {var} 提取失败: {e}")
                        continue

            if all_results:
                result = pd.concat(all_results, ignore_index=True)
                print(f"成功提取 {len(result)} 条记录")
                return result
            else:
                print("没有成功提取任何数据")
                return pd.DataFrame()

        except Exception as e:
            print(f"站点数据提取失败: {e}")
            return pd.DataFrame()

    def extract_ndvi_for_stations(self, ndvi_data, ndvi_transform, station_locations):
        """从NDVI数据中提取各站点的植被指数值"""
        print("从NDVI数据中提取站点值...")

        if ndvi_data is None or ndvi_transform is None:
            print("NDVI数据或transform为空，返回NaN")
            return [np.nan] * len(station_locations)

        extracted_values = []

        # 创建一个坐标网格用于快速查找
        height, width = ndvi_data.shape

        for _, row in tqdm(station_locations.iterrows(), total=len(station_locations)):
            lon, lat = row['经度'], row['纬度']
            try:
                # 使用rasterio的坐标转换函数
                row_idx, col_idx = rowcol(ndvi_transform, lon, lat)

                # 确保索引在有效范围内
                if (0 <= row_idx < height and 0 <= col_idx < width):
                    # 直接读取栅格值，避免坐标转换错误
                    value = ndvi_data[int(row_idx), int(col_idx)]
                    extracted_values.append(float(value) if not np.isnan(value) else np.nan)
                else:
                    extracted_values.append(np.nan)
            except Exception as e:
                print(f"站点 {row.get('站点ID', 'unknown')} NDVI值提取失败: {e}")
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

    def preprocess_year(self, year):
        """处理单年数据，使用双线性插值重采样至统一空间分辨率"""
        print(f"\n{'='*50}")
        print(f"开始处理 {year} 年数据")
        print(f"{'='*50}")

        # 加载PM2.5数据（按年份过滤）
        pm25_pattern = os.path.join(self.raw_data_dir, 'pm25_site_*.xlsx')
        pm25_data = self.load_pm25_files(pm25_pattern)

        if pm25_data is None:
            print(f"{year} 年：PM2.5数据加载失败")
            return None

        # 过滤指定年份的数据
        pm25_year = pm25_data[pm25_data['日期'].str.startswith(str(year))]

        if len(pm25_year) == 0:
            print(f"{year} 年：没有找到对应的PM2.5数据")
            return None

        print(f"{year} 年：找到 {len(pm25_year)} 条PM2.5记录")

        # 处理站点位置（先处理，用于确定目标网格范围）
        stations = self.process_station_locations(pm25_year)

        # 创建目标网格（基于站点范围加缓冲）
        lon_min, lon_max = stations['经度'].min() - 0.1, stations['经度'].max() + 0.1
        lat_min, lat_max = stations['纬度'].min() - 0.1, stations['纬度'].max() + 0.1
        target_lons, target_lats = self.create_target_grid(lon_min, lon_max, lat_min, lat_max)
        print(f"{year} 年：目标网格 {len(target_lons)}x{len(target_lats)}, 分辨率 {self.target_resolution}度")

        # 加载并重采样气象数据
        meteo_pattern = os.path.join(self.raw_data_dir, '*.grib')
        meteo_data = self.load_meteorological_data_optimized(meteo_pattern)

        if meteo_data is None:
            meteo_pattern = os.path.join(self.raw_data_dir, '*.nc')
            meteo_data = self.load_meteorological_data_optimized(meteo_pattern)

        if meteo_data is None:
            print(f"{year} 年：气象数据加载失败")
            return None

        # 按年份过滤气象数据
        if 'time' in meteo_data.coords:
            meteo_data = meteo_data.sel(time=meteo_data.time.dt.year == year)
            print(f"{year} 年：气象数据过滤后时间范围: {meteo_data.time.values.min()} ~ {meteo_data.time.values.max()}")

        # 双线性插值重采样气象数据到目标网格
        lon_coord = 'lon' if 'lon' in meteo_data.coords else 'longitude'
        lat_coord = 'lat' if 'lat' in meteo_data.coords else 'latitude'
        print(f"{year} 年：重采样气象数据到目标网格...")
        meteo_data = self.resample_xarray_to_grid(meteo_data, target_lons, target_lats, lon_coord, lat_coord)

        # 加载并重采样NDVI数据（按年份加载）
        ndvi_pattern = os.path.join(self.raw_data_dir, f'ndvi_{year}.nc')
        ndvi_data, ndvi_transform, ndvi_crs = self.load_ndvi_data(ndvi_pattern)

        if ndvi_data is not None and ndvi_transform is not None:
            print(f"{year} 年：重采样NDVI数据到目标网格...")
            ndvi_data, ndvi_transform = self.resample_raster_to_grid(ndvi_data, ndvi_transform, target_lons, target_lats)

        # 加载并重采样夜间灯光数据（按年份加载）
        nightlight_pattern = os.path.join(self.raw_data_dir, f'nightlight_{year}.gz')
        nightlight_data, nightlight_transform, nightlight_crs = self.load_nightlight_data(nightlight_pattern)

        if nightlight_data is not None and nightlight_transform is not None:
            print(f"{year} 年：重采样夜间灯光数据到目标网格...")
            nightlight_data, nightlight_transform = self.resample_raster_to_grid(nightlight_data, nightlight_transform, target_lons, target_lats)

        # 从气象grid提取站点数据（重采样后的数据）
        print(f"{year} 年：开始提取气象站点数据...")
        meteo_stations = self.extract_spatial_data_xarray(meteo_data, stations)

        # 从夜间灯光提取站点数据
        print(f"{year} 年：开始提取夜间灯光数据...")
        nightlight_values = self.extract_nightlight_for_stations(
            nightlight_data, nightlight_transform, stations
        )

        # 从NDVI提取站点数据
        print(f"{year} 年：开始提取NDVI数据...")
        ndvi_values = self.extract_ndvi_for_stations(
            ndvi_data, ndvi_transform, stations
        )

        # 创建气象特征
        print(f"{year} 年：开始创建气象特征...")
        meteo_features = self.create_features(meteo_stations)

        # 整合所有数据 - 使用正确的列名进行合并
        print(f"{year} 年：整合所有数据...")

        # 首先将PM2.5数据的日期转换为datetime格式以便匹配
        pm25_year = pm25_year.copy()
        pm25_year['日期'] = pd.to_datetime(pm25_year['日期'])

        # 检查气象特征数据
        if meteo_features is not None and len(meteo_features) > 0:
            print(f"  气象特征列: {meteo_features.columns.tolist()}")
            print(f"  气象特征样本数: {len(meteo_features)}")

            # 将PM2.5日期列重命名以便合并
            if 'time' in meteo_features.columns:
                pm25_for_merge = pm25_year.rename(columns={'日期': 'time'})
                # 如果气象数据有站点ID，也参与合并
                if '站点ID' in meteo_features.columns:
                    final_data = pd.merge(
                        pm25_for_merge,
                        meteo_features,
                        on=['time', '站点ID'],
                        how='left'
                    )
                else:
                    final_data = pd.merge(
                        pm25_for_merge,
                        meteo_features,
                        on=['time'],
                        how='left'
                    )
            else:
                final_data = pm25_year.copy()
        else:
            print(f"  警告：没有气象特征数据")
            final_data = pm25_year.copy()

        # 添加夜间灯光值和NDVI值（静态特征，直接按站点添加）
        # 创建站点到值的映射
        if nightlight_values and len(nightlight_values) == len(stations):
            site_to_nightlight = dict(zip(stations['站点ID'].values, nightlight_values))
            final_data['nightlight'] = final_data['站点ID'].map(site_to_nightlight)
        else:
            final_data['nightlight'] = np.nan

        if ndvi_values and len(ndvi_values) == len(stations):
            site_to_ndvi = dict(zip(stations['站点ID'].values, ndvi_values))
            final_data['ndvi'] = final_data['站点ID'].map(site_to_ndvi)
        else:
            final_data['ndvi'] = np.nan

        # 处理缺失值
        final_data = final_data.dropna(subset=['PM2.5'])

        # 只对数值列使用均值填充
        numeric_columns = final_data.select_dtypes(include=[np.number]).columns
        final_data[numeric_columns] = final_data[numeric_columns].fillna(final_data[numeric_columns].mean())

        # 保存处理后的数据
        output_path = os.path.join(self.processed_data_dir, f'processed_data_{year}.parquet')
        final_data.to_parquet(output_path, index=False)
        print(f"{year} 年：预处理完成，数据已保存至: {output_path}")
        print(f"{year} 年：共处理 {len(final_data)} 条记录")

        # 返回一些统计信息
        memory_usage = final_data.memory_usage(deep=True).sum() / 1024 / 1024  # MB
        print(f"{year} 年：数据文件大小: {memory_usage:.2f} MB")

        return final_data

    def preprocess_years(self, start_year, end_year):
        """处理多年的数据"""
        print(f"开始处理 {start_year} 到 {end_year} 年的数据...")

        results = {}

        for year in range(start_year, end_year + 1):
            try:
                year_data = self.preprocess_year(year)
                if year_data is not None:
                    results[year] = year_data
                    print(f"{year} 年处理完成")
                else:
                    print(f"{year} 年处理失败，跳过")
            except Exception as e:
                print(f"{year} 年处理过程中出错: {e}")
                continue

        # 合并多年的数据（可选）
        if results:
            combined_data = pd.concat(results.values(), ignore_index=True)
            combined_output = os.path.join(self.processed_data_dir, 'processed_data_combined.parquet')
            combined_data.to_parquet(combined_output, index=False)
            print(f"\n多年数据处理完成！")
            print(f"合并后的数据已保存至: {combined_output}")
            print(f"总记录数: {len(combined_data)}")
            return combined_data

        return None

    def preprocess_all_data(self):
        """完整的数据预处理流程（保持向后兼容）"""
        print("开始数据预处理...")

        # 尝试优化版本
        try:
            # 检查是否有年份文件
            meteo_files = glob.glob(os.path.join(self.raw_data_dir, '*.nc'))
            if meteo_files:
                # 尝试提取年份
                years = []
                for file in meteo_files:
                    match = re.search(r'(\d{4})', file)
                    if match:
                        years.append(int(match.group(1)))

                if years:
                    start_year = min(years)
                    end_year = max(years)
                    print(f"检测到年份范围：{start_year}-{end_year}")
                    return self.preprocess_years(start_year, end_year)
        except Exception as e:
            print(f"优化版本处理失败，使用原始方法: {e}")

        # 回退到原始方法
        print("使用原始方法进行数据处理...")

        # 加载数据
        pm25_pattern = os.path.join(self.raw_data_dir, 'pm25_site_*.xlsx')
        meteo_pattern = os.path.join(self.raw_data_dir, '*.nc')
        ndvi_pattern = os.path.join(self.raw_data_dir, 'ndvi_*.nc')
        nightlight_pattern = os.path.join(self.raw_data_dir, 'nightlight_*.gz')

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
        if hasattr(meteo_data, 'to_dataframe'):
            meteo_stations = self.extract_spatial_data_xarray(meteo_data, stations)
        else:
            meteo_stations = self.extract_spatial_data(meteo_data, stations)

        # 从夜间灯光提取站点数据
        nightlight_values = self.extract_nightlight_for_stations(
            nightlight_data, nightlight_transform, stations
        )

        # 从NDVI提取站点数据
        ndvi_values = self.extract_ndvi_for_stations(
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