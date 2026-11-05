import numpy as np
from Gauss_Jordan import Elimination
import matplotlib.pyplot as plt
import pandas as pd
"""Program that takes ticker data and fits a 4th degree polynomial to it"""

class Poly:
    def __init__(self,window,Prices):
        self.TimePoints= np.linspace(-1.0,1.0,num=window)
        self.Prices=Prices

    def FourthFit (self):

        #build Matrix M for 4th degree polynomial
        M=np.column_stack([np.ones(len(self.TimePoints)),self.TimePoints,self.TimePoints**2,self.TimePoints**3,self.TimePoints**4])

        #make fourth degree polynomial from coefficients
        self.Polynomial= np.polynomial.Polynomial(Elimination(MatrixA=M.T@M,VectorB=M.T@self.Prices),symbol="t")

    def Bands (self):
        pass

    def TestFit (self):
        return np.polynomial.polynomial.polyfit(self.TimePoints,self.Prices,4)[::-1]

    def Visualizer(self,dates,ticker):
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(dates, self.Prices, marker="o", linestyle="none", label="close")

        #evaluate the fitted polynomial at the same time points used for the fit
        if not hasattr(self, "Polynomial"):
            self.FourthFit()
        ax.plot(dates, self.Polynomial(self.TimePoints), label="4th degree fit")

        ax.set_xlabel("Date")
        ax.set_ylabel("Price")
        ax.set_title(f"{ticker} closing prices")
        ax.legend()
        plt.show()
