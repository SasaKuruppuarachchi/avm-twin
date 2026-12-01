import json
def cyl(name, base, d, h, op, body=None):
    p={"name":name,"base":base,"diameter":d,"height":h,"axis":"X","operation":op}
    if body: p["body_name"]=body
    else: p["targets"]=["grip_pins"]
    return {"command":"solid.cylinder","params":p}
c=[cyl("PivotBoltP",[-17.2,46,0],5,34.4,"new","grip_pins"),
   cyl("PivotBoltN",[-17.2,-46,0],5,34.4,"join")]
for sg,n in ((1,"P"),(-1,"N")):
    c+= [cyl("BoltHeadF"+n,[17.2,sg*46,0],8.5,2,"join"), cyl("BoltHeadR"+n,[-19.2,sg*46,0],8.5,2,"join")]
c+= [cyl("SpacerFront",[8.1,-46,0],8,6,"join"), cyl("SpacerRear",[-14.1,46,0],8,6,"join")]
c+= [cyl("SlotPinPos",[-5.5,-79,63],5,21.1,"join"), cyl("SlotPinPosHeadA",[14.1,-79,63],8,1.5,"join"), cyl("SlotPinPosHeadB",[-5.5,-79,63],8,1.5,"join"),
     cyl("SlotPinNeg",[-15.6,79,63],5,21.1,"join"), cyl("SlotPinNegHeadA",[-15.6,79,63],8,1.5,"join"), cyl("SlotPinNegHeadB",[4,79,63],8,1.5,"join")]
import os, sys
# Output folder for the SolidCraft batch files: argv[1], $SOLIDCRAFT_BATCH_DIR, or build_scripts/out/
OUT = (sys.argv[1] if len(sys.argv) > 1 else
       os.environ.get("SOLIDCRAFT_BATCH_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")))
os.makedirs(OUT, exist_ok=True)
B = os.path.join(OUT, "")
json.dump({"commands":c},open(B+'pins.json','w'))
post=[{"command":"solid.combine","params":{"target":"grip_pad_pos","tools":["grip_arm_pos"],"operation":"cut","keep_tools":True,"name":"PadPosFit"}},
      {"command":"solid.combine","params":{"target":"grip_pad_neg","tools":["grip_arm_neg"],"operation":"cut","keep_tools":True,"name":"PadNegFit"}}]
allc=[]
for k in ["arms","pads","slider","saddlepad","bracket","collar","mount","pins"]:
    allc+=json.load(open(B+k+'.json'))['commands']
allc+=post
json.dump({"commands":allc},open(B+'all_gripper.json','w')); print(len(allc))
