; These environmental instruments are appended to the frozen base orchestra.
instr 35
ia limit p8,.0005,p3*.44
ir limit p9,.0005,p3*.48
isustain limit p3-ia-ir,.0002,p3+.0002
ae linseg 0,ia,1,isustain,1,ir,0
kcentre line p5,p3,p6
kcentre limit kcentre,20,sr*.45
ibw limit p7,20,sr*.45
awhite rand 1,0.5
apink pinkish 1,0,20,347
acolor = (1-p12)*awhite + p12*apink
afilter reson acolor,kcentre,ibw,1
abal balance afilter,acolor
amod oscili p11*.5,p10,giSine
amod = 1-p11*.5+amod
out abal*p4*ae*amod
endin

instr 36
ia limit p7,.0005,p3*.44
ir limit p8,.0005,p3*.48
isustain limit p3-ia-ir,.0002,p3+.0002
ae linseg 0,ia,1,isustain,1,ir,0
kfreq line p5,p3,p6
kvib oscili p12,p11,giSine
kfreq = kfreq*pow(2,kvib/1200)
kfreq limit kfreq,20,sr*.45
amod oscili p10*.5,p9,giSine
amod = 1-p10*.5+amod
asig oscili p4,kfreq,giSine
out asig*ae*amod
endin

; Legacy environmental noise event 32 is routed to 37 by the TTA renderer.
instr 37
an rand p4,0.5
af reson an,p5,p6,2
idecay = (p7 < .001 ? .001 : p7)
itail = p3-p7-.0015
itail = (itail < .001 ? .001 : itail)
ae expseg .001,.0015,1,idecay,.01,itail,.0001
out af*ae
endin
