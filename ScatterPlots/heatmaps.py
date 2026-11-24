# This script creates heatmaps of the forest fire data
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('QtAgg')
import matplotlib.pyplot as plt

data = pd.read_csv('ScatterPlots/forest_fires.csv')
X = data[['X']].X
Y = data[['Y']].Y
A = data[['area']].area
month = data[['month']].month
day = data[['day']].day
dmc = data[['DMC']].DMC
DC = data[['DC']].DC 
ISI = data[['ISI']].ISI
temp = data[['temp']].temp 
RH = data[['RH']].RH 
wind = data[['wind']].wind

plt.figure()
plt.scatter(X, Y, c=A)
plt.colorbar
plt.xlabel('X')
plt.ylabel('Y')
plt.title('Location and Area')

plt.figure()
plt.scatter(month, A)
plt.xlabel('Month')
plt.ylabel('Area')

plt.figure()
plt.scatter(day, A)
plt.xlabel('Day')
plt.ylabel('Area')

plt.figure()
plt.scatter(dmc, A)
plt.xlabel('DMC')
plt.ylabel('Area')

plt.figure()
plt.scatter(DC, A)
plt.xlabel('DC')
plt.ylabel('Area')

plt.figure()
plt.scatter(ISI, A)
plt.xlabel('ISI')
plt.ylabel('Area')

plt.figure()
plt.scatter(temp, A)
plt.xlabel('Temp')
plt.ylabel('Area')

plt.figure()
plt.scatter(RH, A)
plt.xlabel('RH')
plt.ylabel('Area')

plt.figure()
plt.scatter(wind, A)
plt.xlabel('Wind')
plt.ylabel('Area')
plt.show()