"""decode every frame of a video; prints OK n path or BAD n path error"""
import av,sys
f=sys.argv[1]
try:
    c=av.open(f); n=0
    for fr in c.decode(video=0): n+=1
    print("OK",n,f)
except Exception as e: print("BAD",n,f,str(e)[:80])
