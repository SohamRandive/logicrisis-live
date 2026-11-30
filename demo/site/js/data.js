'use strict';
/* ════════════════════════════════════════════════════════════════
   STATIC CONSTANTS — from data/*.json + environment/world.py
   ════════════════════════════════════════════════════════════════ */

const CITY_LL = {
  Mumbai:[19.076,72.877], Delhi:[28.704,77.102], Kolkata:[22.573,88.363],
  Chennai:[13.082,80.270], Bangalore:[12.972,77.595], Hyderabad:[17.385,78.486],
  Pune:[18.520,73.856], Ahmedabad:[23.023,72.572], Jaipur:[26.912,75.787], Surat:[21.170,72.831],
};
const PORT_CITIES = new Set(["Mumbai","Chennai","Kolkata"]);

const ROAD_ROUTES = [
  {id:"Mumbai-Pune",          from:"Mumbai",    to:"Pune",       dist:150,  hw:"NH-48"},
  {id:"Mumbai-Ahmedabad",     from:"Mumbai",    to:"Ahmedabad",  dist:530,  hw:"NH-48"},
  {id:"Mumbai-Surat",         from:"Mumbai",    to:"Surat",      dist:290,  hw:"NH-48"},
  {id:"Mumbai-Hyderabad",     from:"Mumbai",    to:"Hyderabad",  dist:710,  hw:"NH-65"},
  {id:"Mumbai-Chennai",       from:"Mumbai",    to:"Chennai",    dist:1330, hw:"NH-48"},
  {id:"Delhi-Jaipur",         from:"Delhi",     to:"Jaipur",     dist:280,  hw:"NH-48"},
  {id:"Delhi-Ahmedabad",      from:"Delhi",     to:"Ahmedabad",  dist:950,  hw:"NH-48"},
  {id:"Delhi-Kolkata",        from:"Delhi",     to:"Kolkata",    dist:1500, hw:"NH-19"},
  {id:"Delhi-Mumbai",         from:"Delhi",     to:"Mumbai",     dist:1400, hw:"NH-48"},
  {id:"Delhi-Hyderabad",      from:"Delhi",     to:"Hyderabad",  dist:1550, hw:"NH-44"},
  {id:"Delhi-Chennai",        from:"Delhi",     to:"Chennai",    dist:2200, hw:"NH-44"},
  {id:"Kolkata-Hyderabad",    from:"Kolkata",   to:"Hyderabad",  dist:1500, hw:"NH-16"},
  {id:"Kolkata-Chennai",      from:"Kolkata",   to:"Chennai",    dist:1670, hw:"NH-16"},
  {id:"Kolkata-Mumbai",       from:"Kolkata",   to:"Mumbai",     dist:2050, hw:"NH-19"},
  {id:"Chennai-Bangalore",    from:"Chennai",   to:"Bangalore",  dist:350,  hw:"NH-44"},
  {id:"Chennai-Hyderabad",    from:"Chennai",   to:"Hyderabad",  dist:630,  hw:"NH-44"},
  {id:"Bangalore-Hyderabad",  from:"Bangalore", to:"Hyderabad",  dist:570,  hw:"NH-44"},
  {id:"Bangalore-Pune",       from:"Bangalore", to:"Pune",       dist:840,  hw:"NH-48"},
  {id:"Pune-Hyderabad",       from:"Pune",      to:"Hyderabad",  dist:560,  hw:"NH-65"},
  {id:"Ahmedabad-Jaipur",     from:"Ahmedabad", to:"Jaipur",     dist:670,  hw:"NH-48"},
  {id:"Surat-Ahmedabad",      from:"Surat",     to:"Ahmedabad",  dist:260,  hw:"NH-48"},
  {id:"Jaipur-Surat",         from:"Jaipur",    to:"Surat",      dist:740,  hw:"NH-48"},
  {id:"Hyderabad-Bangalore",  from:"Hyderabad", to:"Bangalore",  dist:570,  hw:"NH-44"},
  {id:"Kolkata-Delhi",        from:"Kolkata",   to:"Delhi",      dist:1500, hw:"NH-19"},
];

/* Lanes keep to open water: around Sri Lanka, then up the Hooghly to Kolkata.
   Distances match environment/world.py SEA_EDGES. */
const WEST_COAST=[[18.85,72.5],[15.5,73.1],[12.5,74.2],[9.8,75.7],[7.5,77.3],[5.5,80.0],[5.5,81.2],[7.0,82.4]];
const HOOGHLY=[[19.8,87.3],[20.8,87.9],[21.5,88.1],[22.05,88.1]];
const SEA_ROUTES = [
  {id:"sea-Mumbai-Chennai",  from:"Mumbai",  to:"Chennai", wpts:[...WEST_COAST,[10.0,81.4],[12.6,80.8]], dist:2875},
  {id:"sea-Chennai-Kolkata", from:"Chennai", to:"Kolkata", wpts:[[13.5,80.9],[16.0,82.8],[18.6,85.3],...HOOGHLY], dist:1402},
  {id:"sea-Mumbai-Kolkata",  from:"Mumbai",  to:"Kolkata", wpts:[...WEST_COAST,[13.0,84.6],...HOOGHLY], dist:4001},
];

/* The 13 roads of the Python simulation. The scripted showcase uses all of ROAD_ROUTES. */
const CORE_ROADS = new Set(["Mumbai-Pune","Mumbai-Ahmedabad","Mumbai-Surat","Delhi-Jaipur","Delhi-Ahmedabad",
  "Kolkata-Hyderabad","Chennai-Bangalore","Chennai-Hyderabad","Bangalore-Hyderabad","Bangalore-Pune",
  "Pune-Hyderabad","Ahmedabad-Jaipur","Surat-Ahmedabad"]);

const AGENTS = [
  {id:"carrier_0",       label:"Carrier-0",    icon:"🚛", cls:"carrier",   color:"#00d4ff", region:"West"},
  {id:"warehouse_0",     label:"Warehouse-0",  icon:"🏭", cls:"warehouse", color:"#b14dff", region:"South"},
  {id:"customs_broker_0",label:"Customs-0",    icon:"📋", cls:"customs",   color:"#ffb020", region:"West"},
  {id:"insurer_0",       label:"Insurer-0",    icon:"🛡️", cls:"insurer",   color:"#00ff9d", region:"North"},
  {id:"shipper_0",       label:"Shipper-0",    icon:"📦", cls:"shipper",   color:"#ff4466", region:"South"},
  {id:"geo_analyst_0",   label:"GeoAnalyst-0", icon:"🌐", cls:"geo",       color:"#00e6cc", region:"North"},
];

const DIS = {
  w: {flood:0.45, port_strike:0.25, road_closure:0.30},
  flood: {
    Mumbai:    {freq:3, sev:[3,5], note:"NH-48 flooded (ref: 2005 Mumbai 944mm/day)"},
    Chennai:   {freq:3, sev:[3,5], note:"Bay of Bengal cyclone (ref: 2015 Chennai floods)"},
    Hyderabad: {freq:2, sev:[2,4], note:"Musi river flood (ref: 2020 Hyderabad floods)"},
    Kolkata:   {freq:2, sev:[2,4], note:"Cyclone-driven Bay of Bengal corridor flooding"},
    Bangalore: {freq:1, sev:[1,3], note:"Urban flooding (ref: 2022 IT corridor disruption)"},
    Surat:     {freq:2, sev:[2,4], note:"Tapi river flood (ref: 2006 — 14-day submersion)"},
    Ahmedabad: {freq:1, sev:[1,3], note:"Sabarmati river overflow"},
    Delhi:     {freq:1, sev:[1,2], note:"Yamuna river flooding, NH-24 disruptions"},
    Pune:      {freq:1, sev:[1,3], note:"Mutha river — Mumbai-Pune expressway closures"},
    Jaipur:    {freq:0.5,sev:[1,2], note:"Aravalli range flash floods (rare)"},
  },
  port: {
    Mumbai: {sev:[2,5], note:"JNPT wage/outsourcing dispute (ref: 2022 3-day, 2016 5-day)"},
    Chennai:{sev:[3,5], note:"Container tariff dispute (ref: 2018 7-day, 2014 12-day)"},
    Kolkata:{sev:[2,4], note:"Dock workers' dispute (ref: 2021 4-day strike)"},
  },
  road: [
    {id:"Mumbai-Pune",         note:"NH-48 landslide/rain (8 closures/year avg)"},
    {id:"Delhi-Jaipur",        note:"NH-48 fog/accident (12 closures/year avg)"},
    {id:"Bangalore-Hyderabad", note:"NH-44 landslide/bridge repair"},
    {id:"Chennai-Bangalore",   note:"NH-44 Krishnagiri ghat landslide"},
    {id:"Mumbai-Ahmedabad",    note:"NH-48 heavy rain/accident"},
    {id:"Kolkata-Hyderabad",   note:"NH-16 cyclone/flood damage"},
  ],
  heal: {"1":[2,4],"2":[3,6],"3":[4,8],"4":[6,10],"5":[8,14]},
};

const OD = {
  bulk:[
    {from:"Kolkata",  to:"Delhi",    com:"Steel/Jute"},
    {from:"Kolkata",  to:"Mumbai",   com:"Coal/Jute"},
    {from:"Ahmedabad",to:"Mumbai",   com:"Chemicals/Textiles"},
    {from:"Jaipur",   to:"Delhi",    com:"Marble/Stone"},
    {from:"Surat",    to:"Ahmedabad",com:"Textiles/Diamonds"},
    {from:"Hyderabad",to:"Kolkata",  com:"Cement/Granite"},
    {from:"Chennai",  to:"Kolkata",  com:"Iron Ore"},
    {from:"Delhi",    to:"Kolkata",  com:"Machinery/Fertilisers"},
  ],
  standard:[
    {from:"Pune",     to:"Delhi",    com:"Auto Parts (Pune hub)"},
    {from:"Chennai",  to:"Mumbai",   com:"Auto Parts (Chennai hub)"},
    {from:"Delhi",    to:"Mumbai",   com:"FMCG/Electronics"},
    {from:"Bangalore",to:"Hyderabad",com:"IT Equipment/Electronics"},
    {from:"Mumbai",   to:"Chennai",  com:"Chemicals/Plastics"},
    {from:"Ahmedabad",to:"Delhi",    com:"Textiles/Garments"},
    {from:"Surat",    to:"Mumbai",   com:"Diamonds/Gems"},
    {from:"Delhi",    to:"Bangalore",com:"Consumer Goods"},
  ],
  cold_chain:[
    {from:"Hyderabad",to:"Mumbai",   com:"Pharma APIs (bulk)"},
    {from:"Hyderabad",to:"Delhi",    com:"Bulk Pharma APIs"},
    {from:"Hyderabad",to:"Chennai",  com:"Vaccines/Biologics"},
    {from:"Bangalore",to:"Mumbai",   com:"Biotech/Pharma"},
    {from:"Pune",     to:"Delhi",    com:"Perishable Food/Dairy"},
    {from:"Ahmedabad",to:"Mumbai",   com:"Processed Food"},
    {from:"Chennai",  to:"Hyderabad",com:"Seafood/Marine Products"},
    {from:"Kolkata",  to:"Delhi",    com:"Fish/Poultry (perishable)"},
  ],
  urgent:[
    {from:"Mumbai",   to:"Delhi",    com:"Medical Devices"},
    {from:"Delhi",    to:"Mumbai",   com:"Defence/Aerospace Parts"},
    {from:"Bangalore",to:"Chennai",  com:"Semiconductor/Electronics"},
    {from:"Chennai",  to:"Bangalore",com:"Critical Auto Parts (JIT)"},
    {from:"Hyderabad",to:"Bangalore",com:"Pharma Raw Materials"},
    {from:"Mumbai",   to:"Kolkata",  com:"Emergency Medical Supplies"},
    {from:"Delhi",    to:"Jaipur",   com:"Express Courier/E-commerce"},
    {from:"Pune",     to:"Hyderabad",com:"Critical Engineering Parts"},
  ],
};
const TW={bulk:.40,standard:.30,cold_chain:.20,urgent:.10};
const VR={bulk:[800,8000],standard:[2000,18000],cold_chain:[6000,55000],urgent:[9000,90000]};
const WR={bulk:[12,48],standard:[4,22],cold_chain:[1,12],urgent:[.5,6]};
const DR={bulk:[8,18],standard:[6,16],cold_chain:[4,10],urgent:[2,6]};
const PRI={bulk:1,standard:2,cold_chain:3,urgent:4};

/* Documented baseline scores from inference.py (seed=42) — for the Grader section */
const BASELINE_TASKS = [
  {id:"single_route_recovery",   name:"Single Route Recovery",    diff:"Easy",        score:1.0000, pass:true},
  {id:"coalition_logistics",     name:"Coalition Logistics",      diff:"Medium",      score:1.0000, pass:true},
  {id:"cascade_failure_recovery",name:"Cascade Failure Recovery", diff:"Hard",        score:0.7954, pass:true},
  {id:"cold_chain_emergency",    name:"Cold Chain Emergency",     diff:"Medium-Hard", score:0.9167, pass:true},
  {id:"negotiation_sprint",      name:"Negotiation Sprint",       diff:"Medium",      score:0.6000, pass:true},
  {id:"national_recovery",       name:"National Recovery",        diff:"Expert",      score:0.7570, pass:true},
  {id:"earthquake_relief",       name:"Earthquake Relief",      diff:"Hard",        score:1.0000, pass:true},
  {id:"capacity_crunch",         name:"Capacity Crunch ★",        diff:"Hard",        score:0.3942, pass:false},
  {id:"jit_breakdown",           name:"JIT Breakdown",            diff:"Medium-Hard", score:0.9804, pass:true},
];
const BASELINE_AVG = 0.8271;

/* Random utils */
const R=()=>Math.random();
const Ri=(a,b)=>Math.floor(R()*(b-a+1))+a;
const Rc=arr=>arr[Math.floor(R()*arr.length)];
function Rw(obj){
  const k=Object.keys(obj),v=Object.values(obj),tot=v.reduce((a,b)=>a+b,0);
  let r=R()*tot;for(let i=0;i<k.length;i++){r-=v[i];if(r<=0)return k[i];}return k[k.length-1];
}
