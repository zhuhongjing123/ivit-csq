import timeit

n = 1000000
k = 7

shift_time = timeit.timeit(lambda: n >> k, number=1000000)
div_time1 = timeit.timeit(lambda: n // (2 ** k), number=1000000)
div_time2 = timeit.timeit(lambda: n // 128, number=1000000)

print(f">> k    time: {shift_time:.6f} 秒")
print(f"// 2^k  time: {div_time1:.6f} 秒")
print(f"// 128  time: {div_time2:.6f} 秒")

