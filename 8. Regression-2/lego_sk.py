from sklearn import linear_model

from lego import set_data_collect

def use_sklearn():
    reg = linear_model.Ridge(alpha=0.5)
    lgX, lgY = [], []
    set_data_collect(lgX, lgY)
    reg.fit(lgX, lgY)
    print(f"the best model from Ridge Regression is:\n{reg.coef_}\nwith constant term: {reg.intercept_}")

if __name__ == '__main__':
    use_sklearn()