"""A finite menu of verified routes for start 9, sharing the same initial box."""
import json
from pathlib import Path
from oriented import prove

HERE=Path(__file__).resolve().parent
def main():
    x=json.loads((HERE/'starts.json').read_text())[9]['initial']
    rows=[]
    for i,(lo,hi,k,n) in enumerate([
        ('49.999','50',26,26),('35','35.001',1,27),
        ('40','40.001',1,27),('45','45.001',1,27),
        ('35','35.001',5,27),('40','40.001',5,27),
        ('40','40.001',26,27),('36','36.001',26,28),
        ('35','35.01',1,27),('40','40.01',1,27),
    ]):
        schedule=[(lo,hi)]*k+[('50','50')]*(n-k)
        row=dict(index=i,weight=[lo,hi],early_updates=k,steps=n)
        try:
            cert=prove(x,'1e-6','0',steps=n,schedule=schedule)
        except ValueError as e:
            row.update(status='inconclusive',reason=str(e))
        else:
            cert['schedule']=schedule
            row.update(status='certified',radial_updates=cert['radial_updates'])
            (HERE/f'branch_{i}.json').write_text(json.dumps(cert,indent=2))
        rows.append(row)
        (HERE/'branches.json').write_text(json.dumps(rows,indent=2))
        print(row,flush=True)
if __name__=='__main__':main()
