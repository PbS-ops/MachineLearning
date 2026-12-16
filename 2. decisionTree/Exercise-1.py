from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn import tree
import os

path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dataset', 'lenses.txt')
with open(path, encoding='utf-8') as fr:
  rows = [inst.strip().split('\t') for inst in fr if inst.strip()]

X_str = [row[:-1] for row in rows]
y_str = [row[-1] for row in rows]

# OneHotEncoder 1.2+ 用 sparse_output，老的 sparse= 参数已删除
onehot = OneHotEncoder(sparse_output=False)
X = onehot.fit_transform(X_str)
le = LabelEncoder()
y = le.fit_transform(y_str)

clf = tree.DecisionTreeClassifier(criterion='entropy')
clf.fit(X, y)

# 特征名：把 onehot 展开后的列名拼出来，export_text/graphviz 读得懂
featNames = onehot.get_feature_names_out(['age', 'prescript', 'astigmatic', 'tearRate'])

# 方案 A：纯文本，不需要任何外部依赖
print(tree.export_text(clf, feature_names=list(featNames)))

# 方案 B：Graphviz 源码。存在 .dot 文件里，
# 想看图片需另装 Graphviz 系统程序（https://graphviz.org/download/）再 `dot -Tpdf` 转换
dotFile = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dataset', 'lenses.dot')
with open(dotFile, 'w', encoding='utf-8') as f:
  tree.export_graphviz(clf, out_file=f, feature_names=list(featNames),
                       class_names=le.classes_, filled=True, rounded=True)
print('dot 已写入:', dotFile)
