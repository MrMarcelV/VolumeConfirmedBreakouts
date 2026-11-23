import pandas as pd
import numpy as np

class BackTester:
    def __init__(self):
        self.Breakouts = [] 
        self.FeatureArray = []
        self.Exits = []
        self.Opens = []
        self.Closes = []

    def Standardize(self,MagCap,DerLow,DerHigh,mu,sigma):
        """cap the magnitude column (column 0) at the training percentile
        values above the cap are set to the cap, not removed, so the row stays in the data
        Args:
            MagCap: magnitude cap from training
            DerLow: derivative lower bound from training
            DerHigh: derivative upper bound from training
            mu: mean values from traingin
            sigma: standard deviation values from training"""

        NumCapped=(self.X[:,0]>MagCap).sum()
        self.X[:,0]=np.minimum(self.X[:,0],MagCap)
        print(f"Magnitude cap {MagCap:.3f}, rows capped {NumCapped} of {self.X.shape[0]}")

        #cap the derivative column (column 2) on both tails, slopes can be extreme in either direction
        NumCappedDer=((self.X[:,2]<DerLow)|(self.X[:,2]>DerHigh)).sum()
        self.X[:,2]=np.clip(self.X[:,2],DerLow,DerHigh)
        print(f"Derivative caps [{DerLow:.5f}, {DerHigh:.5f}], rows capped {NumCappedDer} of {self.X.shape[0]}")

        self.X=(self.X-mu)/sigma

    def ArrayBuilder(self):
        """Takes python lists of appended breakouts changes their dims to be used by the backtesting system"""
        Breakouts= np.asarray(self.Breakouts,dtype=bool)
        A=np.asarray(self.FeatureArray,dtype=float)
        A=A[Breakouts][:,1:]

        self.X=A
