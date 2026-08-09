import numpy as np
import pandas as pd
import GPy
import matplotlib.pyplot as plt
import xgboost as xgb
import shap
from matplotlib.font_manager import FontProperties
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from GPy.models import GPRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error as mse
from sklearn.metrics import mean_absolute_error as mae


def distribution_display(paras):
    font1 = FontProperties(family='Times New Roman', size=14, weight='bold')
    font2 = FontProperties(family='Times New Roman', size=12)
    plt.figure(figsize=(8.5, 10), dpi=120)
    plt.hist(paras, bins=20, color='cornflowerblue', edgecolor='mediumblue', rwidth=0.8)
    plt.ylabel('Counts', fontproperties=font1)
    plt.xlabel('Improved ratio of PCE', fontproperties=font1)
    plt.xticks(fontproperties=font2)
    plt.yticks(fontproperties=font2)
    plt.show()


def model_display(y_train, y_train_predicted, y_test, y_test_predicted):
    font1 = FontProperties(family='Times New Roman', size=24, weight='bold')
    font2 = FontProperties(family='Times New Roman', size=22)
    plt.figure(figsize=(6, 5.5), dpi=120)
    plt.plot([0, 0.25], [0, 0.25], ':', color='dimgrey', lw=1.5)
    ax1 = plt.scatter(y_train, y_train_predicted, color='cornflowerblue',
                      edgecolors='mediumblue', s=100, alpha=0.8)
    plt.xlabel('True Value', fontproperties=font1)
    plt.ylabel('Predicted Value', fontproperties=font1)
    plt.tick_params(direction='in')
    plt.xticks(fontproperties=font2)
    plt.yticks(fontproperties=font2)
    ax2 = plt.scatter(y_test, y_test_predicted, color='salmon',
                      edgecolors='tomato', s=100, alpha=0.8)
    plt.legend((ax1, ax2), ('Train', 'Test'), fontsize=24,
               handletextpad=0.02, borderpad=0.02, prop=font2)
    plt.tight_layout()
    plt.show()


def error_cal(y_train, y_train_predicted, y_test, y_test_predicted):
    train_rmse = np.sqrt(mse(y_train, y_train_predicted))
    test_rmse = np.sqrt(mse(y_test, y_test_predicted))
    train_mae = mae(y_train, y_train_predicted)
    test_mae = mae(y_test, y_test_predicted)
    print('RMSE of Train Set: {:.2}'.format(train_rmse))
    print('RMSE of Test Set: {:.2}'.format(test_rmse))
    print('MAE of Train Set: {:.2}'.format(train_mae))
    print('MAE of Test Set: {:.2}'.format(test_mae))


def rf_reg(inputs, ratio):
    np.random.seed(31)
    x_train, x_test, y_train, y_test = train_test_split(inputs, ratio, test_size=0.15)

    rf_model = RandomForestRegressor(n_estimators=30, max_depth=6)
    rf_model.fit(x_train, y_train)
    y_train_predicted = rf_model.predict(x_train)
    y_test_predicted = rf_model.predict(x_test)
    error_cal(y_train, y_train_predicted, y_test, y_test_predicted)
    model_display(y_train, y_train_predicted, y_test, y_test_predicted)


def gb_reg(inputs, ratio):
    np.random.seed(19)
    x_train, x_test, y_train, y_test = train_test_split(inputs, ratio, test_size=0.15)

    gb_model = GradientBoostingRegressor(n_estimators=35, max_depth=7)
    gb_model.fit(x_train, y_train)
    y_train_predicted = gb_model.predict(x_train)
    y_test_predicted = gb_model.predict(x_test)
    error_cal(y_train, y_train_predicted, y_test, y_test_predicted)
    model_display(y_train, y_train_predicted, y_test, y_test_predicted)


def svr_reg(inputs, ratio):
    np.random.seed(18)
    x_train, x_test, y_train, y_test = train_test_split(inputs, ratio, test_size=0.15)

    svr_model = SVR(C=5, epsilon=0.005)
    svr_model.fit(x_train, y_train)
    y_train_predicted = svr_model.predict(x_train)
    y_test_predicted = svr_model.predict(x_test)
    error_cal(y_train, y_train_predicted, y_test, y_test_predicted)
    model_display(y_train, y_train_predicted, y_test, y_test_predicted)


def mlp_reg(inputs, ratio):
    np.random.seed(27)
    x_train, x_test, y_train, y_test = train_test_split(inputs, ratio, test_size=0.15)

    nn_model = MLPRegressor(hidden_layer_sizes=[36, 24, 8], alpha=0.015, activation='relu',
                            max_iter=10000, solver='adam', verbose=False, tol=1e-7)
    nn_model.fit(x_train, y_train)
    y_train_predicted = nn_model.predict(x_train)
    y_test_predicted = nn_model.predict(x_test)
    error_cal(y_train, y_train_predicted, y_test, y_test_predicted)
    model_display(y_train, y_train_predicted, y_test, y_test_predicted)


def gp_reg(inputs, ratio):
    np.random.seed(27)
    x_train, x_test, y_train, y_test = train_test_split(inputs, ratio, test_size=0.15, random_state=3)

    var_dim = x_train.shape[1]
    kernel = GPy.kern.Exponential(input_dim=var_dim, ARD=True)
    kernel.lengthscale.constrain_bounded(1e-2, 1)
    kernel.variance.constrain_bounded(4.5e-3, 1e-1)
    gp_model = GPRegression(x_train.values, y_train.values.reshape(-1, 1), kernel=kernel)
    gp_model.randomize()
    gp_model.optimize_restarts(num_restarts=10, verbose=False, messages=False)

    y_train_predicted, y_train_ver = gp_model.predict(np.array(x_train.values))
    y_test_predicted, y_test_var = gp_model.predict(np.array(x_test.values))
    error_cal(y_train, y_train_predicted, y_test, y_test_predicted)
    model_display(y_train, y_train_predicted, y_test, y_test_predicted)


def xgb_reg(inputs, ratio):
    np.random.seed(27)
    x_train, x_test, y_train, y_test = train_test_split(inputs, ratio, test_size=0.15)

    xgb_model = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=80, learning_rate=0.10,
                                 max_depth=6, min_child_weight=1, gamma=0, subsample=0.8, colsample_bytree=0.8,
                                 reg_alpha=0.001, random_state=27)
    xgb_model.fit(x_train, y_train)

    y_train_predicted = xgb_model.predict(x_train)
    y_test_predicted = xgb_model.predict(x_test)
    error_cal(y_train, y_train_predicted, y_test, y_test_predicted)
    model_display(y_train, y_train_predicted, y_test, y_test_predicted)


def shap_analysis(inputs, ratio):
    np.random.seed(13)
    model = RandomForestRegressor(n_estimators=30, max_depth=6)
    model.fit(inputs, ratio)
    explainer = shap.TreeExplainer(model, shap.utils.sample(inputs, 30))
    shap_values = explainer.shap_values(inputs)

    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = 'Times new Roman'
    plt.rcParams['font.size'] = 16
    plt.rcParams['font.weight'] = 'bold'
    shap.summary_plot(shap_values, inputs, plot_type='layered_violin')


if __name__ == '__main__':
    data = pd.read_csv('Fingerprints.csv')
    data = data.drop(data.columns[:6], axis=1)
    data = data.drop(columns=['ACH2CH2A>1', 'QCH2A', 'Fragments'])
    X = data.iloc[:, 1:]
    Y = data['Improved_Ratio']
    # distribution_display(Y)

    rf_reg(X, Y)
    # shap_analysis(X, Y)

