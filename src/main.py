import pandas as pd
import PolynomialMethods as pm
import numpy as np
import BreakoutModel as BM
import BackTest as BT
from pathlib import Path

def StockReader(path):
    """Funciton that reads a csv file to return a pandas data frame with stock history"""
    return pd.read_csv(path,parse_dates=["date"]).sort_values("date").reset_index(drop=True)

def StockSlicer(StockData,index):
    """Function that takes price history and extracts 56 days from some starting index
    window=StockData.iloc[index:index+56]
    ClosingPrices=window["close"].to_numpy()
    Dates=window["date"]
    Volumes=window["volume"].to_numpy()
    OpeningPrices=window["open"].to_numpy()
    if len(ClosingPrices) < 56:
        return 0
    else:
        return ClosingPrices,Volumes,OpeningPrices"""
    pass

def GetHistory(DataPath:Path,TickerFile:str):
    FilePath=DataPath/TickerFile
    CompleteHistory = StockReader(FilePath)
    n=CompleteHistory.shape[0]
    return CompleteHistory,n

def PolyBandStrategy(CompleteHistory:pd.DataFrame,window:int=56):
    """Breakout/exit strategy based on 4th order polynomial fit bands.
    Breakout: close crosses above the upper band.
    Exit: close crosses below the lower band after at least one breakout.

    Any strategy passed to DataAggregator must follow this signature and return:
         breakout: list[bool], one entry per window
         Exit: list[bool], one entry per window
         features: list[list[float]], one row per window (NaN rows where no breakout)
         EntryPrices: array of prices aligned with breakout/Exit, used by LabelGenerator
    """
    ClosingPrices=CompleteHistory["close"].to_numpy()
    OpeningPrices=CompleteHistory["open"].to_numpy()
    Volumes=CompleteHistory["volume"].to_numpy()
    n=len(ClosingPrices)
    upper=[]
    lower=[]
    breakout=[]
    Exit=[]
    features=[]
    nan4=[np.nan]*4
    for index in range(0,n-(window-1)):
        CPs=ClosingPrices[index:index+window]
        Vols=Volumes[index:index+window]
        Stock=pm.Poly(window=window,Prices=CPs,Volumes=Vols)
        Stock.FourthFit()
        Up,Low,Val=Stock.Bands()
        upper.append(Up)
        lower.append(Low)

        #make sure at least two days are processed
        if len(upper)>1 and (CPs[-1] > upper[-1]) and CPs[-2]<=upper[-2]:
            Mag,Angle=Stock.MagnitudeAndAngle()
            features.append([CPs[-1],Mag,Angle,Stock.Derivative(ClosingPrice=CPs[-1])])
            breakout.append(True)
        else:
            features.append(nan4)
            breakout.append(False)
        #make sure at least two days are processed and there is a preceeding breakout
        if len(lower)>1 and (CPs[-1] <= lower[-1]) and CPs[-2]>lower[-2] and any(breakout):
            Exit.append(True)
        else:
            Exit.append(False)
    return breakout,Exit,features,OpeningPrices[window-1:]

def DataAggregator(
        Model:BM.BreakoutModel,
        DataPath:Path,
        TickerList:Path,
        Strategy=PolyBandStrategy,
        **StrategyKwargs,
        ):
    """Function that aggregates data into feature array and label vector
    Args:
         Model: breakout model class
         DataPath: Path to where ticker history files are held, must be CSV files
         TickerList: Path to csv of which tickers will be used
         Strategy: callable(CompleteHistory, **StrategyKwargs) -> (breakout, Exit, features, EntryPrices)
         StrategyKwargs: extra keyword arguments forwarded to Strategy (e.g. window=56) """

    ScreenedTickers = pd.read_csv(TickerList,usecols=["ticker"])
    for ticker in ScreenedTickers["ticker"]:
            CompleteHistory,n=GetHistory(DataPath,ticker+".csv")
            breakout,Exit,features,EntryPrices=Strategy(CompleteHistory,**StrategyKwargs)
        
            Model.Breakouts.extend(breakout)
            Model.FeatureArray.extend(features)
            Model.LabelGenerator(breakout,Exit,EntryPrices)
            Model.Tickers.extend([ticker]*len(breakout))
            Model.Exits.extend(Exit)

            #strategy output starts at the first full window, not day 0
            #offset = days skipped (window-1 for PolyBandStrategy), computed so any strategy lines up
            offset=n-len(breakout)
            Aligned=CompleteHistory.iloc[offset:]
            Model.Opens.extend(Aligned["open"].to_numpy())
            Model.Closes.extend(Aligned["close"].to_numpy())
            Model.Dates.extend(Aligned["date"].to_numpy())




if __name__ == "__main__":
    root= Path(__file__).parent.parent
    ScreenedTickers = root/"data"/"ScreenedTickersTrain.csv"
    DataPath1 = root/"data"/"raw"/"2007_2009"
    DataPath2 = root/"data"/"raw"/"2012-2014" 
    Model=BM.BreakoutModel()
    DataAggregator(Model=Model,DataPath=DataPath1,TickerList=ScreenedTickers)
    DataAggregator(Model,DataPath2,ScreenedTickers)   
            
    Model.ArrayBuilder()
    Model.Standardize()
    Model.CheckSize()
    Model.regression(learningRate=0.1,threshold=1e-8,epochs=3000)     
    Model.plot_history()


    ScreenedTickers = root/"data"/"ScreenedTickersTest.csv"
    DataPath1 = root/"data"/"raw"/"2020-2022"
    DataPath2 = root/"data"/"raw"/"2024-2026" 
    TestModel=BM.BreakoutModel()
    DataAggregator(Model=TestModel,DataPath=DataPath1,TickerList=ScreenedTickers)
    DataAggregator(Model=TestModel,DataPath=DataPath2,TickerList=ScreenedTickers)


    #Stock.Visualizer(Dates,"MCHP")