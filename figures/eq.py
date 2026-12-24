import sys,json,numpy as np
sys.path.insert(0,sys.argv[1])
from model import field, features, POINTS, FOV, image_jacobian, jac_fd
for f in ['certificate_8.json','certificate_9.json','certificate_0.json']:
    s=np.array(json.load(open(sys.argv[1].rstrip('/')+'/'+f))['route']['start'])
    x=s.copy()
    for k in range(20000):
        x=x+0.02*field(x,1e4)
    for it in range(20):
        F=field(x,1e4); Jf=jac_fd(lambda y: field(y,1e4),x,1e-7)
        x=x-np.linalg.solve(Jf,F)
    y,p=features(x)
    print(f, np.round(x,6), 'tnorm %.4f'%np.linalg.norm(x[:3]), 'rot %.2f deg'%np.degrees(np.linalg.norm(x[3:])), 'mindepth %.4f'%p[:,2].min(), 'margin %.4f'%np.min(FOV-abs(y.reshape(-1,2))), '|F| %.1e'%np.linalg.norm(field(x,1e4)))
np.save('eq.npy',x)
