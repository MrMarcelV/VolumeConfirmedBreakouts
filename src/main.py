import pandas as pd
import PolynomialMethods as pm
from pathlib import Path

def StockReader(Path,index):
    Stock=pd.read_csv(Path,parse_dates=["date"]).sort_values("date")
    Prices=Stock["close"].to_numpy()[index:index+56]
    Dates=Stock["date"][index:index+56]
    if len(Prices) < 56:
        return 0
    else:
        return Prices,Dates
    
    
if __name__ == "__main__":
    root= Path(__file__).parent.parent
    FilePath=root/"data"/"raw"/"2007_2009"/"MCHP.CSV"
    CPs,Dates=StockReader(FilePath,0)
    
    Stock=pm.Poly(window=56,Prices=CPs)
    Stock.FourthFit()

    Stock.Visualizer(Dates,"MCHP")