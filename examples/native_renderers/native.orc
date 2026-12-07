sr=48000
ksmps=16
nchnls=1
0dbfs=1
seed 347
giSine ftgen 1, 0, 8192, 10, 1
giRise ftgen 2, 0, 4096, 19, 0.5, 0.5, 270, 0.5

instr 10
chnset p4,"f0"
chnset p5,"voice"
chnset p6,"f1"
chnset p7,"b1"
chnset p8,"f2"
chnset p9,"b2"
chnset p10,"f3"
chnset p11,"b3"
chnset p12,"bright"
endin

; Legacy speech turbulence (20) and unlabelled noise bursts (32) are silent
; even when an archived .sco is played directly with this orchestra.
instr 20, 32
turnoff
endin

instr 100
kf portk chnget:k("f0"),.008,120
kv portk chnget:k("voice"),.003
k1 portk chnget:k("f1"),.008,500
k2 portk chnget:k("f2"),.008,1500
k3 portk chnget:k("f3"),.008,2500
kb1 portk chnget:k("b1"),.008,80
kb2 portk chnget:k("b2"),.008,110
kb3 portk chnget:k("b3"),.008,160
kh portk chnget:k("bright"),.008,.5
kf limit kf,55,500
a1 fof 1,kf,max(k1,150),0,max(kb1,40),.001,.022,.007,64,giSine,giRise,p3,0,1
a2 fof 1,kf,max(k2,450),0,max(kb2,40),.001,.022,.007,64,giSine,giRise,p3,0,1
a3 fof 1,kf,max(k3,900),0,max(kb3,40),.001,.022,.007,64,giSine,giRise,p3,0,1
a0 oscili .07,kf,giSine
asig=(a1 + a2*(.40+.24*kh) + a3*(.18+.18*kh) + a0)*kv*.30
out asig
endin

instr 30
ia=limit(p6,.0005,p3*.44)
ir=limit(p7,.0005,p3*.48)
isustain limit p3-ia-ir,.0002,p3+.0002
ae linseg 0,ia,1,isustain,1,ir,0
asig oscili p4,p5,giSine
out ae*asig
endin

instr 31
asig pluck p4,p5,p5,0,1
ibright limit p6,0,1
ae expon 1,p3,.008+.15*(1-ibright)
out asig*ae
endin

instr 33
ia=limit(p8,.0005,p3*.44)
ir=limit(p9,.0005,p3*.48)
isustain limit p3-ia-ir,.0002,p3+.0002
ae linseg 0,ia,1,isustain,1,ir,0
asig fof p4,p5,p6,0,p7,.001,.022,.007,64,giSine,giRise,p3,0,1
out ae*asig
endin

; One strike excites two damped modes. There is no sustained noise source.
instr 34
ifreq limit p5,25,sr*.45
ispread limit p6,0,sr*.45
idec limit p7,.001,8
a1 oscili .72*p4,ifreq,giSine
a2 oscili .28*p4,min(sr*.45,ifreq+.5*ispread),giSine
atime line 0,p3,p3
ae = exp(-4.60517*atime/idec)
iattack limit p3*.1,0,.001
irelease limit p3*.25,0,.005
afade linen 1,iattack,p3,irelease
out (a1+a2)*ae*afade
endin
