import pandas as pd
import PolynomialMethods as pm
import numpy as np
import matplotlib.pyplot as plt

class BreakoutModel:
    def __init__(self):
        self.Breakouts = [] 
        self.LabelVector = [] #python list of labels for training
        self.FeatureArray = []
        self.Tickers=[]
        self.Opens=[]  #per day prices/dates aligned with Breakouts (first full window onward), used by the backtester
        self.Closes=[]
        self.Dates=[]
        self.Exits=[]
        
    def LabelGenerator(self,Breakouts,ExitPoints,OpeningPrices,Horizon=None):
        """Function that generates vector array for judging breakout events for one stock and appends it to the compelete label vector"""
        n=len(Breakouts)
        LabelVector=[np.nan]*n
        #Loop through breakout
        for i in range(0,n):
            if Horizon:
                if not Breakouts[i]: #if breakout event happened search for next closest exit pt
                    continue
                else:
                    if (i+1+Horizon) >=n : #if exit point is last day no sell data for next day exclude
                        continue                    
                    SellPrice=OpeningPrices[i+1+Horizon]
                PurchasePrice = OpeningPrices[i+1] #get entry price (next days open after breakout)
                LabelVector[i]=SellPrice > PurchasePrice #+PurchasePrice*(1+cost) factor in some cost for broker fees etc
            else:
                if not Breakouts[i]: #if breakout event happened search for next closest exit pt
                    continue
                else:
                    try: #if no exit point in data exclude from training labels
                        ExitIndex=ExitPoints.index(True,i) #sell on lower band cross
                    except ValueError:
                        continue
                    if (ExitIndex) + 1 >=n : #if exit point is last day no sell data for next day exclude
                        continue

                PurchasePrice = OpeningPrices[i+1] #get entry price (next days open after breakout)
                SellPrice=OpeningPrices[ExitIndex+1] #get exit price (next days open after closing event)
                LabelVector[i]=SellPrice > PurchasePrice #+PurchasePrice*(1+cost) factor in some cost for broker fees etc

        self.LabelVector.extend(LabelVector)

    def Standardize(self,percentile=99):
        """TRAINING ONLY: learn the caps, mean and std from self.X, then apply them to self.X
        the learned values are saved so test data can be transformed with the same numbers (see Transform)"""
        #magnitude (column 0) capped on the top only, values above the cap are set to the cap, not removed
        self.MagCap=np.percentile(self.X[:,0],percentile)
        #derivative (column 2) capped on both tails, slopes can be extreme in either direction
        self.DerLow=np.percentile(self.X[:,2],100-percentile) #e.g. 1st percentile
        self.DerHigh=np.percentile(self.X[:,2],percentile)    #e.g. 99th percentile

        self.X=self.Cap(self.X)
        #mean and std are computed AFTER capping so the outliers don't inflate them
        self.mu=self.X.mean(axis=0)
        self.sigma=self.X.std(axis=0)
        self.X=(self.X-self.mu)/self.sigma

    def Cap(self,X):
        """Clip a feature array (columns: magnitude, angle, derivative) with the saved TRAINING caps
        returns a new array, the input is not changed"""
        X=np.array(X,dtype=float) #copy
        NumCapped=(X[:,0]>self.MagCap).sum()
        X[:,0]=np.minimum(X[:,0],self.MagCap)
        NumCappedDer=((X[:,2]<self.DerLow)|(X[:,2]>self.DerHigh)).sum()
        X[:,2]=np.clip(X[:,2],self.DerLow,self.DerHigh)
        print(f"Magnitude cap {self.MagCap:.3f}, rows capped {NumCapped} of {X.shape[0]}")
        print(f"Derivative caps [{self.DerLow:.5f}, {self.DerHigh:.5f}], rows capped {NumCappedDer} of {X.shape[0]}")
        return X

    def Transform(self,X):
        """Apply the training caps, mean and std to any feature array"""
        return (self.Cap(X)-self.mu)/self.sigma

    def Predict(self,Features):
        """Probability that a breakout trade is profitable, using the trained weights
        Args:
            Features: raw (not capped/standardized) array, columns magnitude, angle, derivative"""
        Z=self.Transform(Features)@self.Weights+self.Bias
        return 1/(1+np.exp(-Z))

    def ArrayBuilder(self):
        """Takes python lists of appended breakouts and labels and changes their dims to be used by the regression system"""
        Breakouts= np.asarray(self.Breakouts,dtype=bool)
        Y=np.asarray(self.LabelVector,dtype=float)
        A=np.asarray(self.FeatureArray,dtype=float)
        mask = Breakouts & ~np.isnan(Y) #make list where if true it means valid breakout and Label present, use to trim down full feautre and label vector
        Y = Y[mask]
        A=A[mask][:,1:]

        self.X, self.Y=A,Y
        #print(Y)
        #print(A)

    def CheckSize(self):
        print (f"Feature Array Dims {self.X.shape},Label Vector Dims {self.Y.shape}")
        print(f"Average Feature Size {self.X.mean(axis=0)}")
        print(f"Stadnard Deviation of each feautre {self.X.std(axis=0)}")
        print(f"Range of each feautre {self.X.min(axis=0), self.X.max(axis=0)}")
        print(f"Base Rate {self.Y.mean()}")

    def LogLoss(self,Probs:np.ndarray,labels:np.array):
        """Log loss function for determining error between predicted values and label values
            Args:
                Probs: Probability values outputed by model
                labels: label values from training data"""
        return(-(labels*np.log(Probs)+(1-labels)*np.log(1-Probs)))

    def Gradient(self,Probs,Labels) -> tuple[np.ndarray,np.ndarray]:
        """Function that determines gradient of log loss, defined as
            dL/dp*dp/dz*dz/dw and dL/dp*dp/dz*dz/db where: 
                dl/dp is derivative of log loss with respect to probability
                dp/dz is derivative of probability with respect to pre-activated values
                dz/dw is derivative of pre-activated values with respect to weights
                dz/db is derivatve of pre-activated values with respect to bias
                
                dl/dp=-y/p + (1-y)/(1-p)
                dp/dz=p(1-p)
                dz/dw=X
                dL/dw=X.T@[p-y]
                dl/dw=[p-y]"""
        return(self.X.T@(Probs-Labels),Probs-Labels)


    def regression(self,learningRate,threshold,epochs):
        self.history = {"epoch": [], "loss": [], "val_loss": [], "grad_mag": [],
           "weights": [], "bias": [], "accuracy": []}
        n,m=self.X.shape
        self.Weights=np.zeros(m)
        self.Bias=0.0
        PreviousLoss=np.inf
        step=0
        while True:
            step+=1
            pre_Activation=self.X@self.Weights+self.Bias #calculate model values
            Probabilities = 1 / (1 + np.exp(-pre_Activation)) #convert to probability

            Loss=self.LogLoss(Probs=Probabilities,labels=self.Y) #calculate loss vector
            Mean_L=Loss.sum()/n #caclulate average loss

            prediction=(Probabilities>=0.5).astype(float)
            accuracy=(prediction==self.Y).mean()
            
            gradient_w,gradient_b=self.Gradient(Probs=Probabilities,Labels=self.Y) #calculate gradient matrix
            gradient_w_norm=gradient_w/n 
            gradient_b_mean=gradient_b.mean()
            

            self.history["epoch"].append(step)
            self.history["loss"].append(Mean_L)
            self.history["grad_mag"].append(np.linalg.norm(np.append(gradient_w_norm,gradient_b_mean))) #magnitude of combined gradient vector
            self.history["weights"].append(self.Weights)
            self.history["bias"].append(self.Bias)
            self.history["accuracy"].append(accuracy)

            if (abs(Mean_L-PreviousLoss) < threshold) or step >= epochs:
                break
            
            PreviousLoss=Mean_L
            self.Weights=self.Weights-learningRate*gradient_w_norm #update weights
            self.Bias=self.Bias-learningRate*gradient_b_mean #update bias
        print(f"Resulting Weights {self.Weights}")
        print(f"Resulting Bias {self.Bias}")
        print(f"final loss{Mean_L}")
        print(f"final Accuracy{accuracy}")
        print(f"Number of epochs {step}")

  
        
    def plot_history(self, feature_names=("magnitude", "angle", "derivative"), title="Training history"):
        """Plot loss, gradient norm, weights/bias and accuracy from a training history dict."""
        epochs = np.asarray(self.history["epoch"])
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
        fig.suptitle(title)

        # 1) loss (training, plus validation if recorded)
        ax = axes[0, 0]
        ax.plot(epochs, self.history["loss"], label="train")
        if self.history.get("val_loss"):
            ax.plot(epochs, self.history["val_loss"], label="validation")
        ax.set_ylabel("Mean log-loss")
        ax.set_title("Loss")
        ax.legend()

        # 2) gradient norm on a log scale (it spans orders of magnitude)
        ax = axes[0, 1]
        ax.plot(epochs, self.history["grad_mag"])
        ax.set_yscale("log")
        ax.set_ylabel("‖gradient‖")
        ax.set_title("Gradient norm")

        # 3) weights and bias over time
        ax = axes[1, 0]
        W = np.asarray(self.history["weights"])          # shape (epochs, m)
        for j in range(W.shape[1]):
            label = feature_names[j] if j < len(feature_names) else f"w{j}"
            ax.plot(epochs, W[:, j], label=label)
        ax.plot(epochs, self.history["bias"], "--", label="bias")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Value")
        ax.set_title("Weights and bias")
        ax.legend()

        # 4) accuracy
        ax = axes[1, 1]
        ax.plot(epochs, self.history["accuracy"])      # use "acc" here if that's your key
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy")
        ax.set_title("Accuracy (threshold 0.5)")
        if ax.get_legend_handles_labels()[0]:
            ax.legend()

        for ax in axes.ravel():
            ax.grid(alpha=0.3)
        fig.tight_layout()
        plt.show()


        


