def gradient_ascent_test():
    def f_prime(x_old):
        return -2 * x_old + 4
    x_old = -1
    x_new = 0
    alpha = 0.01
    precision = 0.00000001
    while abs(x_new - x_old) > precision:
        x_old = x_new
        x_new += alpha * f_prime(x_old)
    print("The local maximum occurs at", x_new)

if __name__ == "__main__":
    gradient_ascent_test()