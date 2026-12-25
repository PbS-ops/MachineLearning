from matplotlib import pyplot as plt
import numpy as np

from Exercise2 import load_data, create_tree
from Exercise2 import plot_data as plt2

def plot_data(filename):
    data = load_data(filename)
    n = len(data)
    xcord, ycord = [], []
    for i in range(n):
        xcord.append(data[i][1])
        ycord.append(data[i][2])
    
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.scatter(xcord, ycord, s=20, c='blue', alpha=.5)
    plt.title('Data Points')
    plt.xlabel('X-axis')
    plt.ylabel('Y-axis')
    plt.show()

if __name__ == "__main__":
    plot_data("ex0.txt")
    myMat = np.array(load_data("ex0.txt"))
    print("myMat:\n", myMat)
    print(f"myTree:\n{create_tree(myMat)}")
    
    plt2("ex2.txt")
    myMat2 = np.array(load_data("ex2.txt"))
    print("myMat2:\n", myMat2)
    print(f"myTree2:\n{create_tree(myMat2)}")