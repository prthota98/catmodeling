from catmodeling.classify import ws2catf

print()
ws = 70
print("ws in knots=", ws)
print("cat=", ws2catf(ws, units="knots"))

print()
print("ws in mph=", ws)
print("cat=", ws2catf(ws, units="mph"))
