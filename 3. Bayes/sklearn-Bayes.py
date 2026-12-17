from pathlib import Path
import jieba
import random
from sklearn.naive_bayes import MultinomialNB
import matplotlib.pyplot as plt

def testProcessing(folder_path, test_size=0.2):
  path = Path(folder_path)
  folder_list = path.iterdir()
  dataList, classList = [], []
  
  for folder in folder_list:
    new_folder_path = folder_path / folder.name
    files = new_folder_path.iterdir()
    j = 1
    for file in files:
      if j > 100: break
      
      raw = (new_folder_path / file).read_text(encoding='utf-8', errors='ignore')
      
      word_cut = jieba.cut(raw, cut_all=False)
      word_list = list(word_cut)
      dataList.append(word_list)
      classList.append(folder.name)
      j += 1
  
  data_class_list = list(zip(dataList, classList))
  random.shuffle(data_class_list)
  index = int(len(data_class_list) * test_size) + 1
  train_list = data_class_list[index:]
  test_list = data_class_list[:index]
  train_data_list, train_class_list = zip(*train_list)
  test_data_list, test_class_list = zip(*test_list)
  
  all_words_dict = {}
  for word_list in train_data_list:
    for word in word_list:
      if word in all_words_dict.keys(): all_words_dict[word] += 1
      else: all_words_dict[word] = 1
  
  all_words_tuple_list = sorted(all_words_dict.items(), key=lambda f: f[1], reverse=True)
  all_words_list, all_words_nums = zip(*all_words_tuple_list)
  all_words_list = list(all_words_list)
  return all_words_list, train_data_list, train_class_list, test_data_list, test_class_list

def makeWordsSet(words_file):
  words_set = set()
  with open(words_file, 'r', encoding='utf-8', errors='ignore') as f:
    for line in f.readlines():
      word = line.strip()
      if len(word) > 0: words_set.add(word)
  return words_set

def testFeatures(train_data_list, test_data_list, feature_words):
  def text_features(text, feature_words):
    text_words = set(text)
    features = [1 if word in text_words else 0 for word in feature_words]
    return features
  train_feature_list = [text_features(text, feature_words) for text in train_data_list]
  test_feature_list = [text_features(text, feature_words) for text in test_data_list]
  return train_feature_list, test_feature_list

def words_dict(all_words_list, deleteN, stopwords_set=set()):
  feature_words = []
  n = 1
  for t in range(deleteN, len(all_words_list), 1):
    if n > 1000: break
    if not all_words_list[t].isdigit() and all_words_list[t] not in stopwords_set and 1 < len(all_words_list[t]) < 5: feature_words.append(all_words_list[t])
    n += 1
  return feature_words

def TextClassifier(train_data_list, train_class_list, test_data_list, test_class_list, feature_words):
  classifier = MultinomialNB().fit(train_data_list, train_class_list)
  test_accuracy = classifier.score(test_data_list, test_class_list)
  return test_accuracy
  
if __name__ == '__main__':
  foler_path = Path(__file__).parent / 'SogouC' / 'Sample'
  all_words_list, train_data_list, train_class_list, test_data_list, test_class_list = testProcessing(foler_path)
  
  stopwords_file = Path(__file__).parent / 'SogouC' / 'stopwords_cn.txt'
  stopwords_set = makeWordsSet(stopwords_file)
  
  test_accuracy_list = []
  deleteNs = range(0, 1000, 20)
  for deleteN in deleteNs:
    feature_words = words_dict(all_words_list, deleteN, stopwords_set)
    train_feature_list, test_feature_list = testFeatures(train_data_list, test_data_list, feature_words)
    test_accuracy = TextClassifier(train_feature_list, train_class_list, test_feature_list, test_class_list, feature_words)
    test_accuracy_list.append(test_accuracy)
  
  plt.figure()
  plt.plot(deleteNs, test_accuracy_list)
  plt.title('Relationship of deleteNs and test_accuracy')
  plt.xlabel('deleteNs')
  plt.ylabel('test_accuracy')
  plt.show()