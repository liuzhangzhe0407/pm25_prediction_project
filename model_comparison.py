import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

class ModelComparison:
    def __init__(self):
        self.results = None

    def generate_report(self, processed_data, rf_predictions, bpnn_predictions, actual_values, rf_importance, bpnn_importance, rf_metrics=None, bpnn_metrics=None):
        """生成模型对比报告"""
        print("生成模型对比报告...")

        # 创建结果对象
        self.results = {
            'processed_data': processed_data,
            'rf_predictions': rf_predictions,
            'bpnn_predictions': bpnn_predictions,
            'actual_values': actual_values,
            'rf_importance': rf_importance,
            'bpnn_importance': bpnn_importance,
            'rf_metrics': rf_metrics,
            'bpnn_metrics': bpnn_metrics
        }

        # 1. 模型性能对比
        self._generate_performance_comparison()

        # 2. 特征重要性分析
        self._generate_feature_importance_comparison(rf_importance, bpnn_importance)

        # 3. 统计显著性检验
        self._generate_statistical_significance_test(rf_predictions, bpnn_predictions, actual_values)

        # 4. 结果可视化
        self._generate_visualizations()

        print("模型对比报告生成完成")
        return self.results

    def _generate_performance_comparison(self):
        """生成性能指标对比"""
        print("生成性能指标对比...")

        # 创建性能对比DataFrame
        performance_comparison = pd.DataFrame({
            '指标': ['R2', 'RMSE', 'MAE', 'MPE'],
            '随机森林': [self.results['rf_metrics']['R2'],
                         self.results['rf_metrics']['RMSE'],
                         self.results['rf_metrics']['MAE'],
                         self.results['rf_metrics']['MPE']],
            'BP神经网络': [self.results['bpnn_metrics']['R2'],
                          self.results['bpnn_metrics']['RMSE'],
                          self.results['bpnn_metrics']['MAE'],
                          self.results['bpnn_metrics']['MPE']]
        })

        print("\n模型性能对比:")
        print(performance_comparison.to_string(index=False))

        # 保存性能对比结果
        performance_comparison.to_csv('results/performance_comparison.csv', index=False)

    def _generate_feature_importance_comparison(self, rf_importance, bpnn_importance):
        """生成特征重要性对比"""
        print("生成特征重要性对比...")

        # 合并特征重要性数据
        importance_comparison = pd.DataFrame({
            '特征': rf_importance['feature'],
            '随机森林重要性': rf_importance['importance'],
            'BP神经网络重要性': bpnn_importance['importance']
        })

        # 按重要性排序
        importance_comparison = importance_comparison.sort_values('随机森林重要性', ascending=False)

        # 保存特征重要性对比结果
        importance_comparison.to_csv('results/feature_importance_comparison.csv', index=False)

        print("\nTop 5 特征重要性对比:")
        print(importance_comparison.head().to_string(index=False))

    def _generate_statistical_significance_test(self, rf_predictions, bpnn_predictions, actual_values):
        """生成统计显著性检验结果"""
        print("生成统计显著性检验结果...")

        # 计算预测误差
        rf_errors = np.array(rf_predictions).flatten() - np.array(actual_values).flatten()
        bpnn_errors = np.array(bpnn_predictions).flatten() - np.array(actual_values).flatten()

        # 进行t检验
        t_stat, p_value = stats.ttest_ind(rf_errors, bpnn_errors, equal_var=False)

        # 计算效应量
        effect_size = np.abs(t_stat) / np.sqrt(2 / len(rf_errors))

        # 创建统计显著性检验结果
        significance_results = {
            't统计量': t_stat,
            'p值': p_value,
            '效应量': effect_size,
            '显著吗': p_value < 0.05
        }

        # 保存统计显著性检验结果
        pd.DataFrame([significance_results]).to_csv('results/statistical_significance_test.csv', index=False)

        print("\n统计显著性检验结果:")
        print(f"t统计量: {t_stat:.4f}")
        print(f"p值: {p_value:.4f}")
        print(f"效应量: {effect_size:.4f}")
        print(f"是否显著: {'是' if p_value < 0.05 else '否'}")

    def _generate_visualizations(self):
        """生成结果可视化"""
        print("生成结果可视化...")

        # 配置中文字体
        import matplotlib
        matplotlib.rcParams['font.sans-serif'] = ['SimHei']
        matplotlib.rcParams['axes.unicode_minus'] = False
        matplotlib.rcParams['text.usetex'] = False  # 使用matplotlib内置数学渲染

        # 创建结果目录
        os.makedirs('results/visualizations', exist_ok=True)

        # 确保BPNN预测为一维数组
        bpnn_pred = np.array(self.results['bpnn_predictions']).flatten()
        rf_pred = np.array(self.results['rf_predictions']).flatten()
        actual = np.array(self.results['actual_values']).flatten()

        # 1. 预测值 vs 实际值散点图（双子图）
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # 左图：随机森林
        ax1 = axes[0]
        ax1.scatter(rf_pred, actual, alpha=0.5, c='royalblue')
        ax1.plot([actual.min(), actual.max()],
                [actual.min(), actual.max()], 'r--', lw=2, label='1:1线')
        rf_slope, rf_intercept = np.polyfit(rf_pred, actual, 1)
        x_line = np.array([actual.min(), actual.max()])
        ax1.plot(x_line, rf_slope * x_line + rf_intercept, 'k-', lw=1.5, alpha=0.8, label='回归线')
        rf_r2 = self.results['rf_metrics']['R2']
        rf_rmse = self.results['rf_metrics']['RMSE']
        rf_mpe = self.results['rf_metrics']['MPE']
        mpe_str = f'{rf_mpe:.2f}%' if not np.isnan(rf_mpe) else 'N/A'
        rf_text = f'y = {rf_slope:.3f}x + {rf_intercept:.3f}\n$R^2$ = {rf_r2:.4f}\nRMSE = {rf_rmse:.4f}\nMPE = {mpe_str}'
        ax1.text(0.03, 0.97, rf_text, transform=ax1.transAxes, fontsize=10,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='royalblue', alpha=0.2))
        ax1.set_xlabel('预测值')
        ax1.set_ylabel('实际值')
        ax1.set_title('随机森林')
        ax1.legend(loc='lower right')

        # 右图：BP神经网络
        ax2 = axes[1]
        ax2.scatter(bpnn_pred, actual, alpha=0.5, c='darkorange')
        ax2.plot([actual.min(), actual.max()],
                [actual.min(), actual.max()], 'r--', lw=2, label='1:1线')
        bpnn_slope, bpnn_intercept = np.polyfit(bpnn_pred, actual, 1)
        ax2.plot(x_line, bpnn_slope * x_line + bpnn_intercept, 'k-', lw=1.5, alpha=0.8, label='回归线')
        bpnn_r2 = self.results['bpnn_metrics']['R2']
        bpnn_rmse = self.results['bpnn_metrics']['RMSE']
        bpnn_mpe = self.results['bpnn_metrics']['MPE']
        mpe_str = f'{bpnn_mpe:.2f}%' if not np.isnan(bpnn_mpe) else 'N/A'
        bpnn_text = f'y = {bpnn_slope:.3f}x + {bpnn_intercept:.3f}\n$R^2$ = {bpnn_r2:.4f}\nRMSE = {bpnn_rmse:.4f}\nMPE = {mpe_str}'
        ax2.text(0.03, 0.97, bpnn_text, transform=ax2.transAxes, fontsize=10,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='darkorange', alpha=0.2))
        ax2.set_xlabel('预测值')
        ax2.set_ylabel('实际值')
        ax2.set_title('BP神经网络')
        ax2.legend(loc='lower right')

        plt.tight_layout()
        plt.savefig('results/visualizations/prediction_vs_actual.png')
        plt.close()

        # 2. 预测误差分布
        plt.figure(figsize=(10, 6))
        plt.hist(rf_pred - actual, bins=30, alpha=0.5, label='随机森林')
        plt.hist(bpnn_pred - actual, bins=30, alpha=0.5, label='BP神经网络')
        plt.xlabel('预测误差')
        plt.ylabel('频数')
        plt.title('预测误差分布')
        plt.legend()
        plt.savefig('results/visualizations/prediction_error_distribution.png')
        plt.close()

        # 3. 特征重要性热力图
        plt.figure(figsize=(12, 8))
        rf_imp = self.results['rf_importance'].set_index('feature')
        bpnn_imp = self.results['bpnn_importance'].set_index('feature')
        top_features = rf_imp.nlargest(15, 'importance').index
        importance_df = pd.DataFrame({
            '随机森林重要性': rf_imp.loc[top_features, 'importance'],
            'BP神经网络重要性': bpnn_imp.loc[top_features, 'importance']
        })

        sns.heatmap(importance_df, annot=True, cmap='viridis')
        plt.title('特征重要性对比')
        plt.savefig('results/visualizations/feature_importance_heatmap.png')
        plt.close()

        print("可视化结果已保存到 results/visualizations 目录")

    def get_results(self):
        """获取生成的报告结果"""
        return self.results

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

    # 生成模型对比报告
    comparator = ModelComparison()
    comparator.generate_report(
        processed_data=results['X_test'],
        rf_predictions=results['rf_predictions'],
        bpnn_predictions=results['bpnn_predictions'],
        actual_values=results['y_test'],
        rf_importance=results['rf_importance'],
        bpnn_importance=results['bpnn_importance']
    )

    print("\n模型对比分析完成")