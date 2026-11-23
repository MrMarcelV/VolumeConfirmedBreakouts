import numpy as np
from Gauss_Jordan import Elimination
import matplotlib.pyplot as plt
import pandas as pd
"""Program that takes ticker data and fits a 4th degree polynomial to it"""

class Poly:
    def __init__(self,window,Prices,Volumes):
        self.Window=window #data window for calculating values
        self.TimePoints= np.linspace(-1.0,1.0,num=window) #normalized time frame
        self.Prices=Prices #Closing Prices for window
        self.Volumes=Volumes
        self.Bought=False #variable to track if stock has already been purchased

        #build Matrix M for 4th degree polynomial
        self.M=np.column_stack([np.ones(len(self.TimePoints)),self.TimePoints,self.TimePoints**2,self.TimePoints**3,self.TimePoints**4])

    def FourthFit (self):
        #make fourth degree polynomial from coefficients
        self.R=Elimination(MatrixA=self.M.T@self.M,VectorB=self.M.T@self.Prices)
        #Define polynomial for visualization
        self.Polynomial= np.polynomial.Polynomial(self.R,symbol="t")

    def Bands (self):
        #calculate residuals for curve
        Residuals=self.Prices-self.M@self.R

        #calculate standard deviation of residuals
        StdDev=np.sqrt(Residuals@Residuals/(self.Window-5))

        ValueToday = self.R.sum()

        UpperBand=2*StdDev+ValueToday
        LowerBand=ValueToday-2*StdDev
        return UpperBand,LowerBand,ValueToday

    def NormalizedPriceMovement(self):
        """Method that normalized price movement for the last day"""
        #calculate day to day differences in price
        PriceChanges = np.diff(self.Prices[:-1]) 
        #determin standard deviation of day to day price changes
        Volatility=np.std(PriceChanges,ddof=1)
        if Volatility == 0:
            return np.nan
        
        #return normalized price change for the last day
        return (self.Prices[-1]-self.Prices[-2])/Volatility

    def NormalizedVolume(self):
        """Method that normalizes the volume for the last day"""
        VolMean=np.mean(self.Volumes[:-1])
        if VolMean == 0:
            return np.nan
        return self.Volumes[-1]/VolMean

    def Derivative(self,ClosingPrice):
        """Funciton that calculates analytical derivative of polynomial at the last day
        converts it back to day units (instead of scaled time) and normalized it with refrence to the fitted closing price"""
        Der=[]
        for i in range(0,len(self.R)):
            Der.append(i*self.R[i])
        return((np.array(Der).sum()*2/(self.Window-1))/ClosingPrice) #derivative vaule* 2/(N-1) [conversion back to day units] /divided by fitted day value

    def MagnitudeAndAngle(self):
        NV=self.NormalizedVolume()
        NP=self.NormalizedPriceMovement()
        return np.sqrt(NV**2+NP**2),np.arctan2(NP,NV)

    

    def TestFit (self):
        return np.polynomial.polynomial.polyfit(self.TimePoints,self.Prices,4)[::-1]

    def FitVisualizer(self,dates,ticker):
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

    def HistoryVisualizer(self,History,Closes,Lowers,Uppers,Ends,Breakout,Features,Exits,Ticker):
        """Method that takes three arrays one of closign prices, lower band values and upper band values
        and plots the history of the stratgey"""

        Closes = np.asarray(Closes, dtype=float)
        Lowers = np.asarray(Lowers, dtype=float)
        Uppers = np.asarray(Uppers, dtype=float)
        Ends   = np.asarray(Ends,   dtype=float)
        Breakout = np.asarray(Breakout,dtype=bool)
        Features = np.asarray(Features,dtype=float)
        Exits = np.asarray(Exits,dtype=bool)

        dates = History["date"].to_numpy()[55:]
        lo, hi = 0, 700

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(dates[lo:hi], Closes[lo:hi], color="black", label="close")
        ax.plot(dates[lo:hi], Ends[lo:hi], color="tab:blue", label="fit (today)")
        ax.fill_between(dates[lo:hi], Lowers[lo:hi], Uppers[lo:hi], alpha=0.2, label="±2S band")

        hits = np.where(Breakout[lo:hi])[0] + lo          # real breakout (cross) days in the slice
        pts, = ax.plot(dates[hits], Closes[hits], "^", color="green", markersize=10,
                    picker=True, pickradius=8, label="breakout")

        ExitPts = np.where(Exits[lo:hi])[0]+lo #points where price closes under or equal to lower band
        Ept, =ax.plot(dates[ExitPts], Closes[ExitPts], "^", color="orange", markersize=10,
                     label="Exit Point")

        note = ax.annotate("", xy=(0, 0), xytext=(15, 15), textcoords="offset points",
                        bbox=dict(boxstyle="round", fc="white"),
                        arrowprops=dict(arrowstyle="->"))
        note.set_visible(False)

        def on_pick(event):
            if event.artist is not pts:
                return
            k = hits[event.ind[0]]                         # day index of the clicked marker
            note.xy = (dates[k], Closes[k])
            note.set_text(
                f"{np.datetime_as_string(dates[k], unit='D')}\n"
                f"close {Closes[k]:.2f}\n"
                f"Magnitude {Features[k, 1]:.2f}\n"
                f"Angle {Features[k, 2]:.2f}\n"
                f"slope {Features[k, 3]:.4f}")
            note.set_visible(True)
            fig.canvas.draw_idle()

        fig.canvas.mpl_connect("pick_event", on_pick)
        ax.legend()
        ax.set_title(f"{Ticker}")
        plt.show()

    