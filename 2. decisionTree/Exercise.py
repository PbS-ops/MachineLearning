from sklearn import tree
from sklearn.preprocessing import OrdinalEncoder, LabelEncoder
import os

path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dataset', 'lenses.txt')
with open(path, encoding='utf-8') as fr:
  rows = [inst.strip().split('\t') for inst in fr if inst.strip()]
print(rows)

lensLabels = ['age', 'prescript', 'astigmatic', 'tearRate']

# 前 4 列是特征，最后一列是类别
X_str = [row[:-1] for row in rows]
y_str = [row[-1] for row in rows]

# 把字符串类别编码成数字，sklearn 只接受数值输入
enc = OrdinalEncoder()
X = enc.fit_transform(X_str)
le = LabelEncoder()
y = le.fit_transform(y_str)

clf = tree.DecisionTreeClassifier(criterion='entropy')
clf.fit(X, y)

# 类别数字还原成原来的字符串
print('classes:', le.inverse_transform(clf.classes_))
print(tree.export_text(clf, feature_names=lensLabels))

# 预测一个样本：young / myope / no / reduced
test = enc.transform([['young', 'myope', 'no', 'reduced']])
print('predict:', le.inverse_transform(clf.predict(test)))
