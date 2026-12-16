import time
import numpy as np


class Timer:  #@save
    """Record multiple running times."""
    def __init__(self):
        self.times = []
        self.start()

    def start(self):
        """Start the timer."""
        self.tik = time.time()

    def stop(self):
        """Stop the timer and record the time in a list."""
        self.times.append(time.time() - self.tik)
        return self.times[-1]

    def avg(self):
        """Return the average time."""
        return sum(self.times) / len(self.times)

    def sum(self):
        """Return the sum of time."""
        return sum(self.times)

    def cumsum(self):
        """Return the accumulated time."""
        return np.array(self.times).cumsum().tolist()



class timeit:
    def __enter__(self):
        self.start = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed = time.time() - self.start
        print(f"total time: {elapsed:4f} seconds")





class Accumulator:  #@save
    """在n个变量上累加"""
    def __init__(self, n):
        self.data = [0.0] * n
        self.__activated = False

    def add(self, *args):
        self.data = [a + float(b) for a, b in zip(self.data, args)]
        self.__activated = True

    def reset(self):
        self.data = [0.0] * len(self.data)
        self.__activated = False

    def __getitem__(self, idx):
        return self.data[idx]
    
    def __bool__(self):
        return self.__activated