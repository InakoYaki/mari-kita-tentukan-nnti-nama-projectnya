"""
Starter dataset generator v5 for the masking thesis.
Standard library only. Python 3.9+.

Run: python generate_dataset_final.py
Out: data/train.jsonl, data/dev.jsonl, data/test.jsonl, data/labels.json, data/stats.json
"""
import argparse
import json
import os
import random
import re
import string
from collections import Counter

SPLITS = ("train", "dev", "test")
LABELS = [
    "PERSON", "EMAIL", "PHONE", "PHONE_ID", "ADDRESS_ID", "IP_ADDRESS", "USERNAME",
    "CREDIT_CARD", "BANK_ACCOUNT", "PASSWORD", "API_KEY_TOKEN",
    "NIK", "KK", "NPWP_15", "NPWP_NIK", "BPJS", "SIM_LEGACY", "SIM_NIK",
    "STNK_SERIAL", "AKTA_LAHIR", "PASSPORT",
]
STATUS = {
    "NIK": "verified: 16 digits",
    "KK": "16 digits: region + issue date + serial",
    "NPWP_15": "verified: 15-digit format still issued",
    "NPWP_NIK": "verified: individuals' 16-digit NPWP equals NIK",
    "BPJS": "verified: BPJS Kesehatan 13 digits",
    "STNK_SERIAL": "verified: 8-digit serial on the STNKB",
    "AKTA_LAHIR": "verified for the new model only: ####-LU/LT-ddmmyyyy-####",
    "SIM_LEGACY": "UNVERIFIED: 12-digit and 14-digit forms generated",
    "SIM_NIK": "policy news: new SIM number follows the NIK",
    "PASSPORT": "1-2 letters plus 6-7 digits",
}
TIER2 = ["SIM_LEGACY", "SIM_NIK", "STNK_SERIAL", "AKTA_LAHIR", "PASSPORT", "USERNAME"]

FIRST = {
    "train": "Budi Siti Agus Dewi Rizky Putri Andi Wulan Ahmad Rina Dimas Nur Eko Ratna Yoga Fitri Arif Lina Doni Sari Reza Indah Wahyu Novi Galih Tari Irfan Desi Rudi Mega Teguh Yuni Ilham Anisa Bayu Citra Hadi Lia Asep Euis Ujang Neng Made Ketut Ucok Butet Yohanes Maria Antonius Theresia Fauzan Zahra Rafli Nabila".split(),
    "dev": "Joko Ayu Fajar Slamet Kartika Gilang Puspita Iwan Ningsih Aditya Vina Cahyo Laras Komang Robert Melisa Farhan Salsabila".split(),
    "test": "Bambang Intan Hendra Maya Surya Ratih Yudi Kirana Prasetyo Amel Wawan Dinda Nyoman Daniel Grace Hafiz Aulia Sekar".split(),
}
LAST = {
    "train": "Santoso Rahmawati Wijaya Lestari Pratama Hidayat Kusuma Saputra Wahyuni Siregar Nasution Hutapea Simanjuntak Purnomo Handayani Gunawan Suryadi Maulana Ramadhan Utami Anwar Fauzi Halim Tanjung Harahap Sembiring Kurniawan Safitri Sihombing Mahendra Suhendra Rosmawati".split(),
    "dev": "Nugroho Permata Setiawan Panjaitan Wulandari Hakim Situmorang Puspitasari Iskandar Marpaung Yulianti".split(),
    "test": "Susanto Anggraini Firmansyah Wibowo Lubis Maharani Sinaga Prabowo Damanik Oktaviani Syahputra".split(),
}
STREETS_ID = {
    "train": "Melati Mawar Kenanga Cendana Pahlawan Merdeka Anggrek Flamboyan Teratai Dahlia Kamboja Rajawali Merpati Gatot Subroto Ahmad Yani Veteran".split(),
    "dev": "Cempaka Kutilang Diponegoro Seroja Pattimura Nusantara".split(),
    "test": "Bougenville Cendrawasih Sudirman Wijaya Kusuma Hasanudin Garuda".split(),
}
AREAS = {
    "train": "Kelapa Gading Pondok Indah Bintaro Cibubur Tebet Kemang BSD City Depok Sunter Rawamangun Cinere Pamulang Antapani Buah Batu Rungkut".split(),
    "dev": "Jatiwaringin Sawangan Margonda Tembalang Wiyung".split(),
    "test": "Dago Bandung Ciledug Harapan Indah Lowokwaru Panakkukang".split(),
}
REGIONS = {
    "train": [("Sukamaju","Cilodong","Depok"),("Kebon Baru","Tebet","Jakarta Selatan"),("Menteng Dalam","Tebet","Jakarta Selatan"),("Cipete Selatan","Cilandak","Jakarta Selatan"),("Tegal Alur","Kalideres","Jakarta Barat"),("Rawamangun","Pulo Gadung","Jakarta Timur"),("Dago","Coblong","Bandung")],
    "dev": [("Pondok Pinang","Kebayoran Lama","Jakarta Selatan"),("Kapuk","Cengkareng","Jakarta Barat"),("Karet","Setiabudi","Jakarta Selatan"),("Caturtunggal","Depok","Sleman")],
    "test": [("Lebak Bulus","Cilandak","Jakarta Selatan"),("Sekeloa","Coblong","Bandung"),("Jatirahayu","Pondok Melati","Bekasi"),("Mojolangu","Lowokwaru","Malang")],
}
LANDMARKS = {
    "train": ["rumah hook","depan taman","sebelah masjid","dekat Indomaret","pagar hitam","pojok belokan","seberang sekolah","samping warung","rumah cat putih","belakang pos satpam"],
    "dev": ["dekat Alfamart","pagar hijau","sebelah apotek","seberang pom bensin","rumah nomor dua dari ujung","belakang pasar"],
    "test": ["samping musholla","pagar coklat","depan laundry","seberang puskesmas","ada tiang listrik besar","sebelah tukang fotokopi"],
}
STREETS_EN = {"train":"Maple Oak Cedar Pine Elm Birch Willow Ash".split(),"dev":"Spruce Hazel Poplar".split(),"test":"Magnolia Juniper Sycamore".split()}
CITIES_EN = {"train":"Springfield Rivertown Lakeside Hillview Fairmont".split(),"dev":"Brookdale Westfield".split(),"test":"Ashford Greenport".split()}
CITIES_ID = ["Jakarta Selatan","Bandung","Surabaya","Medan","Semarang","Bekasi","Bogor","Makassar","Yogyakarta","Denpasar","Malang","Palembang"]
EMAIL_DOMAINS = ["contoh.co.id","mail.test","example.com","example.id","kantor.test","example.org","usaha.example","kampus.test"]

SLOT = re.compile(r"\{([A-Z_0-9]+)\}")


def digits(rng, n):
    return "".join(rng.choice(string.digits) for _ in range(n))


def grouped(s, sizes, sep):
    out, i = [], 0
    for n in sizes:
        out.append(s[i:i+n]); i += n
    return sep.join(out)


def nik_like(rng):
    day = rng.randint(1,28) + (40 if rng.random()<0.5 else 0)
    year = rng.choice(list(range(50,100))+list(range(0,11)))
    return f"{rng.randint(11,94)}{digits(rng,4)}{day:02d}{rng.randint(1,12):02d}{year:02d}{digits(rng,4)}"


def id16(rng, s):
    n = nik_like(rng)
    r = rng.random()
    if r < 0.12:
        return grouped(n,[4,4,4,4]," ")
    if r < 0.15:
        return grouped(n,[6,6,4]," ")
    return n


def neg16(rng, s):
    return id16(rng,s) if rng.random()<0.5 else digits(rng,16)


def person(rng, s):
    name = f"{rng.choice(FIRST[s])} {rng.choice(LAST[s])}"
    if rng.random()<0.15:
        name = rng.choice(FIRST[s]) + " " + name
    return name


def person_first(rng, s):
    return rng.choice(FIRST[s])


def email(rng, s):
    f, l = rng.choice(FIRST[s]).lower(), rng.choice(LAST[s]).lower()
    local = rng.choice([f"{f}.{l}{rng.randint(1,99)}", f"{f}{l}", f"{f}_{rng.randint(80,2010)}", f"{f[0]}.{l}"])
    return f"{local}@{rng.choice(EMAIL_DOMAINS)}"


def username(rng, s):
    f, l = rng.choice(FIRST[s]).lower(), rng.choice(LAST[s]).lower()
    return rng.choice([f"{f}_{l}{rng.randint(1,99)}", f"{f}.{l}", f"{f}{rng.randint(100,999)}", f"{l[:4]}{f}{rng.randint(1,99)}"])


def phone(rng, s):
    a,b,c = digits(rng,3),digits(rng,3),digits(rng,4)
    return rng.choice([f"({a}) {b}-{c}",f"{a}-{b}-{c}",f"+1 {a} {b} {c}"])


def phone_id(rng, s):
    op="8"+digits(rng,2); rest=digits(rng,rng.choice([7,8]))
    return rng.choice([f"0{op}{rest}",f"+62{op}{rest}",f"+62 {op}-{rest[:4]}-{rest[4:]}",f"0{op} {rest[:4]} {rest[4:]}",f"62{op}{rest}"])


def address(rng, s):
    kind=rng.choice(["Street","Avenue","Road","Lane"])
    return f"{rng.randint(1,999)} {rng.choice(STREETS_EN[s])} {kind}, {rng.choice(CITIES_EN[s])}"


def address_id(rng, s):
    kel,kec,city=rng.choice(REGIONS[s])
    parts=[f"Jl. {rng.choice(STREETS_ID[s])} No. {rng.randint(1,150)}",f"RT {rng.randint(1,15):02d}/RW {rng.randint(1,12):02d}",f"Kel. {kel}",f"Kec. {kec}",city]
    if rng.random()<0.3: del parts[1]
    return ", ".join(parts)


def address_id_inf(rng, s):
    area=rng.choice(AREAS[s]); st=f"Jalan {rng.choice(STREETS_ID[s])} No. {rng.randint(1,200)}"
    lm=rng.sample(LANDMARKS[s],rng.choice([1,2]))
    form=rng.randrange(4)
    if form==0: return ", ".join([area]+lm+[st])
    if form==1: return ", ".join([st]+lm+[area])
    if form==2: return f"{' '.join(lm)}, {st} {area}"
    return f"{st} {area}"


def ip_address(rng, s):
    return rng.choice([f"192.168.{rng.randint(0,255)}.{rng.randint(1,254)}",f"10.{rng.randint(0,255)}.{rng.randint(0,255)}.{rng.randint(1,254)}",f"172.{rng.randint(16,31)}.{rng.randint(0,255)}.{rng.randint(1,254)}",".".join(str(rng.randint(1,223)) for _ in range(4))])


def luhn_card(rng):
    body=rng.choice(["4","51","52","53","54","55"])
    body += digits(rng,15-len(body))
    total=0
    for i,ch in enumerate(reversed(body)):
        d=int(ch)
        if i%2==0:
            d=d*2-9 if d>4 else d*2
        total+=d
    return body+str((10-total%10)%10)


def credit_card(rng,s):
    n=luhn_card(rng); r=rng.random()
    if r<0.6: return grouped(n,[4]*4," ")
    if r<0.75: return grouped(n,[4]*4,"-")
    return n


def password(rng,s):
    pool=string.ascii_letters+string.digits+"!@#$%"
    if rng.random()<0.4:
        return f"{rng.choice(FIRST[s])}{rng.choice(['@','#','!','_',''])}{rng.randint(10,2030)}"
    return "".join(rng.choice(pool) for _ in range(rng.randint(8,16)))


def api_key(rng,s):
    al=string.ascii_letters+string.digits
    def pick(n,pool=al): return "".join(rng.choice(pool) for _ in range(n))
    return rng.choice(["sk-"+pick(32),"ghp_"+pick(36),"AKIA"+pick(16,string.ascii_uppercase+string.digits)])


def npwp_15(rng,s):
    if rng.random()<0.7:
        return f"{digits(rng,2)}.{digits(rng,3)}.{digits(rng,3)}.{digits(rng,1)}-{digits(rng,3)}.{digits(rng,3)}"
    return digits(rng,15)


def sim_legacy(rng,s):
    if rng.random()<0.6:
        return rng.choice(["-"," ",""]).join([digits(rng,4),digits(rng,4),digits(rng,6)])
    d=f"{rng.randint(50,99):02d}{rng.randint(1,12):02d}{rng.randint(1,34):02d}{rng.randint(1,40):02d}{digits(rng,4)}"
    return d if rng.random()<0.5 else grouped(d,[4,2,2,4],rng.choice([" ",".","-"]))


def kk(rng,s):
    n=f"{rng.randint(11,94)}{digits(rng,4)}{rng.randint(1,28):02d}{rng.randint(1,12):02d}{rng.randint(5,26):02d}{digits(rng,4)}"
    r=rng.random()
    if r<0.12: return grouped(n,[4,4,4,4]," ")
    if r<0.15: return grouped(n,[6,6,4]," ")
    return n


def passport(rng,s):
    letters="".join(rng.choice(string.ascii_uppercase) for _ in range(rng.choice([1,1,2])))
    return letters+digits(rng,rng.choice([6,7,7]))


def akta_lahir(rng,s):
    return f"{digits(rng,4)}-{rng.choice(['LU','LT'])}-{rng.randint(1,28):02d}{rng.randint(1,12):02d}{rng.randint(2000,2026)}-{digits(rng,4)}"


GEN = {
    "PERSON":person,"PERSON_FIRST":person_first,"EMAIL":email,"USERNAME":username,"PHONE":phone,"PHONE_ID":phone_id,
    "ADDRESS_ID":address_id,"ADDRESS_ID_INF":address_id_inf,"IP_ADDRESS":ip_address,"CREDIT_CARD":credit_card,
    "BANK_ACCOUNT":lambda r,s:digits(r,r.choice([10,11,12,13,15])),"PASSWORD":password,"API_KEY_TOKEN":api_key,
    "NIK":id16,"KK":kk,"NPWP_NIK":id16,"SIM_NIK":id16,"NPWP_15":npwp_15,"BPJS":lambda r,s:digits(r,13),
    "SIM_LEGACY":sim_legacy,"STNK_SERIAL":lambda r,s:digits(r,8),"AKTA_LAHIR":akta_lahir,"PASSPORT":passport,
    "NEG8":lambda r,s:digits(r,8),"NEG13":lambda r,s:digits(r,13),"NEG16":neg16,
    "VERSION":lambda r,s:f"{r.randint(1,20)}.{r.randint(0,30)}.{r.randint(0,99)}.{r.randint(0,999)}",
    "PRICE":lambda r,s:f"Rp{r.randint(5,9999)}.000","DATE":lambda r,s:f"{r.randint(1,28):02d}-{r.randint(1,12):02d}-{r.randint(2020,2027)}",
    "CITY":lambda r,s:r.choice(CITIES_ID),"STREET":lambda r,s:"Jalan "+r.choice(STREETS_ID[s]),
}
SLOT_LABEL={"PERSON":("PERSON","FULL"),"PERSON_FIRST":("PERSON","PARTIAL"),"ADDRESS_ID":("ADDRESS_ID","FORMAL"),"ADDRESS_ID_INF":("ADDRESS_ID","INFORMAL")}
LOWERABLE={"PERSON","ADDRESS_ID"}


def cue(train,dev,test):
    return {"train":train.split("|"),"dev":dev.split("|"),"test":test.split("|")}


CUES_ID={
    "NIK":cue("nik {X}|nik gue {X}|ktp gue {X}","NIK: {X}|ktp {X}|nik aku {X}","nomor ktp {X}|nik saya {X}|no. nik {X}"),
    "KK":cue("kk {X}|no kk {X}|kartu keluarga {X}","nomor kk: {X}|kk gue {X}","kk saya {X}|no. kartu keluarga {X}"),
    "NPWP_NIK":cue("npwp baru {X}|npwp 16 digit {X}","npwp terbaru {X}|npwp baru gue {X}","npwp baru saya {X}|npwp yang baru {X}"),
    "NPWP_15":cue("npwp lama {X}|npwp {X}","npwp lama gue {X}|no npwp {X}","npwp lama saya {X}|nomor npwp {X}"),
    "SIM_NIK":cue("sim baru {X}|nomor sim baru {X}","sim terbaru {X}|sim baru gue {X}","sim baru saya {X}|no sim baru {X}"),
    "SIM_LEGACY":cue("sim lama {X}|nomor sim gue {X}","no sim: {X}|sim lama gue {X}","sim lama saya {X}|nomor sim {X}"),
    "BPJS":cue("bpjs {X}|no bpjs {X}|kartu bpjs {X}","nomor bpjs kesehatan {X}|bpjs gue {X}","bpjs saya {X}|no. bpjs {X}"),
    "STNK_SERIAL":cue("nomor seri stnk {X}|stnk {X}","no seri stnk: {X}|stnk gue {X}","seri stnk {X}|stnk saya {X}"),
    "CREDIT_CARD":cue("kartu kredit {X}|cc {X}","kartu {X}|my credit card {X}","nomor kartu kredit {X}|my card {X}"),
    "BANK_ACCOUNT":cue("rekening {X}|no rek {X}|bca {X}","nomor rekening {X}|rek gue {X}","rek saya {X}|account number {X}"),
    "PHONE_ID":cue("hp {X}|wa {X}|telepon {X}","no hp: {X}|nomor hp {X}","nomor wa gue {X}|hubungi {X}"),
    "PHONE":cue("call {X}|phone {X}","tel: {X}|call me at {X}","reach me at {X}|phone number {X}"),
    "EMAIL":cue("email {X}|kirim ke {X}","email: {X}|mail {X}","emailnya {X}|contact me at {X}"),
    "IP_ADDRESS":cue("ip {X}|server {X}","ip address {X}|ip server {X}","host {X}|router ip {X}"),
    "PASSWORD":cue("password {X}|pass {X}","pw: {X}|password gue {X}","passwordnya {X}|pw {X}"),
    "USERNAME":cue("username {X}|user {X}","login: {X}|user gue {X}","username gue {X}|akun {X}"),
    "API_KEY_TOKEN":cue("api key {X}|token {X}","key: {X}|my api key {X}","secret key {X}|bearer token {X}"),
    "PERSON":cue("nama gue {X}|atas nama {X}|temen gue {X}","namanya {X}|mas {X}","a.n. {X}|mbak {X}|{X} yang bakal dateng"),
    "ADDRESS_ID":cue("alamat gue di {X}|rumah gue di {X}|lokasi {X}","kirim ke {X}|alamat: {X}","gue lagi di {X}|alamat {X}"),
    "SIM_LEGACY":cue("sim lama {X}|nomor sim gue {X}|SIM lama gue {X}","no sim: {X}|sim lama gue {X}","sim lama saya {X}|nomor sim lama {X}"),
    "SIM_NIK":cue("sim baru {X}|nomor sim baru {X}","sim terbaru {X}|sim baru gue {X}","sim baru saya {X}|no sim baru {X}"),
    "AKTA_LAHIR":cue("akta kelahiran {X}|no akta {X}|kutipan akta {X}","nomor akta lahir {X}|akta {X}","akta lahir anak gue {X}|no. akta kelahiran {X}"),
    "PASSPORT":cue("paspor {X}|nomor paspor {X}","passport no {X}|paspor gue {X}","paspor saya {X}|no paspor {X}"),
    "NEG":cue("nomor resi {X}|invoice {X}|order {X}","no pesanan {X}|no invoice {X}","kode booking {X}|ref {X}"),
}
CUES_EN={
    "NIK":cue("my NIK is {X}|NIK {X}","citizen ID {X}","resident ID number {X}"),
    "KK":cue("family card number {X}|my KK number is {X}","household card {X}","family card ID {X}"),
    "NPWP_NIK":cue("new NPWP {X}","new tax number {X}","new-format NPWP {X}"),
    "NPWP_15":cue("old NPWP {X}|tax ID {X}","previous NPWP {X}","15-digit NPWP {X}"),
    "CREDIT_CARD":cue("credit card {X}|card number {X}","my credit card is {X}","charge card {X}"),
    "BANK_ACCOUNT":cue("bank account {X}|account no. {X}","my account is {X}","account number {X}"),
    "PHONE_ID":cue("mobile {X}|WhatsApp {X}","my mobile is {X}","cell number {X}"),
    "PHONE":cue("call {X}|phone {X}","call me at {X}","reach me at {X}"),
    "EMAIL":cue("email {X}|my email is {X}","e-mail: {X}","contact me at {X}"),
    "IP_ADDRESS":cue("IP {X}|server {X}","IP address {X}","host {X}"),
    "USERNAME":cue("username {X}|user {X}","login: {X}","account name {X}"),
    "PASSWORD":cue("password {X}|pass {X}","pwd: {X}","passcode {X}"),
    "API_KEY_TOKEN":cue("API key {X}|token {X}","my API key {X}","secret key {X}"),
    "PERSON":cue("my name is {X}|name: {X}","applicant is {X}","Ms. {X}|the client {X}"),
    "ADDRESS_ID":cue("home address {X}|I live at {X}","mailing address: {X}","you can find me at {X}"),
    "SIM_LEGACY":cue("driver's license {X}|old SIM number {X}","license no. {X}|my old SIM is {X}","driving licence number {X}|previous license {X}"),
    "SIM_NIK":cue("new driver's license {X}","new license number {X}","new-format license {X}"),
    "AKTA_LAHIR":cue("birth certificate {X}|birth certificate number {X}","birth cert no. {X}","my child's birth certificate is {X}"),
    "PASSPORT":cue("passport {X}|passport number {X}","passport no. {X}","my passport is {X}"),
    "NEG":cue("tracking number {X}|invoice {X}|order {X}","receipt no. {X}|ticket {X}","booking code {X}|reference {X}"),
}

OPENERS={"id":["tolong bantuin, ","gue mau daftar ulang nih. ","halo, mau minta dibuatin surat. ","ini data buat formulirnya: ","min, akun gue bermasalah. "],"en":["Can you help me? ","I'm filling out an application. ","Hi, I need a letter drafted. ","Here are my details: ","Quick question. "]}
CLOSERS={"id":[". bisa bantu rapikan?",". tolong buatkan pesannya",". apa langkah selanjutnya?"," makasih ya",". tolong dicek"],"en":[". Can you format this?",". Please draft the message.",". What should I do next?",". Thanks!",". Please double-check it."]}
SEPS={"id":[", ",". ",", terus ",", sama ",". oh iya, ","; "],"en":[", ",". ",", and ",". Also, ","; "]}


def slot_for(label,rng):
    if label=="PERSON": return rng.choice(["PERSON","PERSON_FIRST"])
    if label=="ADDRESS_ID": return rng.choice(["ADDRESS_ID","ADDRESS_ID_INF"])
    if label=="NEG": return rng.choice(["NEG8","NEG13","NEG16"])
    return label


def pick_labels(rng,counts):
    k=rng.choices([1,2,3,4,5],[15,25,30,20,10])[0]
    labels=[]
    pool=LABELS+["NEG"]
    while len(labels)<k:
        left=[l for l in pool if l not in labels]
        labels.append(rng.choices(left,weights=[1/(1+counts[l])**2 for l in left])[0])
    return labels


def compose(rng,split,counts,lang):
    cues=CUES_EN if lang=="en" else CUES_ID
    labels=pick_labels(rng,counts)
    clauses=[]
    for label in labels:
        pool=cues.get(label,{}).get(split,[])
        if not pool:
            continue
        clause=rng.choice(pool).replace("{X}","{"+slot_for(label,rng)+"}")
        clauses.append(clause)
    if not clauses:
        return rng.choice(OPENERS[lang])+rng.choice(CLOSERS[lang])
    body=clauses[0]
    for clause in clauses[1:]: body+=rng.choice(SEPS[lang])+clause
    return rng.choice(OPENERS[lang])+body+rng.choice(CLOSERS[lang])


def compose_nopii(rng,split,lang):
    if lang=="en":
        parts=["how do I reset a forgotten password","upgrade the app to version {VERSION}","the plan costs {PRICE} a month","meeting in {CITY} is on {DATE}","where is order {NEG16}","parcel {NEG13} has not arrived"]
    else:
        parts=["cara bikin npwp online gimana ya","kalau kartu bpjs hilang ngurusnya di mana","update aplikasi ke versi {VERSION}","harga servernya {PRICE} per bulan","jadwal rapat tanggal {DATE} di {CITY}","tolong cek resi {NEG13}","invoice {NEG8} belum lunas"]
    chosen=rng.sample(parts,rng.choice([1,2,2,3]))
    sep=rng.choice(SEPS[lang])
    return rng.choice(OPENERS[lang])+sep.join(chosen)+rng.choice(CLOSERS[lang])


def noisy(rng,tpl):
    lower=rng.random()<0.35
    parts=re.split(r"(\{[A-Z_0-9]+\})",tpl)
    for i in range(0,len(parts),2):
        if lower: parts[i]=parts[i].lower()
    return "".join(parts),lower


def fill(tpl,rng,split,lower):
    text,spans,negatives,cursor="",[],[],0
    for m in SLOT.finditer(tpl):
        text+=tpl[cursor:m.start()]
        slot=m.group(1); val=GEN[slot](rng,split)
        label,attr=SLOT_LABEL.get(slot,(slot,None))
        if label in LOWERABLE and lower and rng.random()<0.7: val=val.lower()
        pos={"start":len(text),"end":len(text)+len(val)}
        if label in LABELS:
            spans.append({"label":label,**pos,**({"attr":attr} if attr else {})})
        else:
            negatives.append({"label":"NEG",**pos})
        text+=val; cursor=m.end()
    return text+tpl[cursor:],spans,negatives


def build(split,n,rng,args,seen,seen_values,seen_skeletons):
    rows=[]; counts=Counter(); tries=0
    while len(rows)<n:
        tries+=1
        if tries>n*30: raise RuntimeError("Could not generate enough unique rows")
        lang="en" if rng.random()<args.en_share else "id"
        r=rng.random()
        if r<args.nopii_share:
            kind,tpl="no_pii",compose_nopii(rng,split,lang)
        elif r<args.nopii_share+args.template_share:
            kind,tpl="template",compose(rng,split,counts,lang)
        else:
            kind,tpl="composed",compose(rng,split,counts,lang)
        tpl,lower=noisy(rng,tpl)
        text,spans,negatives=fill(tpl,rng,split,lower)
        key=" ".join(text.lower().split())
        if key in seen:
            continue
        pii_values={text[s["start"]:s["end"]].lower() for s in spans if s["label"] not in ("PERSON",)}
        if pii_values & seen_values:
            continue
        row={"id":f"{split}-{len(rows):05d}","split":split,"lang":lang,"style":"informal" if lower else "formal","kind":kind,"text":text,"spans":spans,"negatives":negatives}
        sk=skeleton(row)
        if sk in seen_skeletons:
            continue
        seen.add(key)
        seen_skeletons.add(sk)
        seen_values.update(pii_values)
        counts.update(s["label"] for s in spans); counts["NEG"]+=len(negatives)
        rows.append(row)
    return rows


def skeleton(row):
    text=row["text"]
    for sp in sorted(row["spans"]+row["negatives"],key=lambda x:-x["start"]):
        text=text[:sp["start"]]+"<"+sp["label"]+">"+text[sp["end"]:]
    return text.lower()


def validate(data):
    values={s:set() for s in SPLITS}
    for split,rows in data.items():
        for row in rows:
            end=0
            for sp in sorted(row["spans"]+row["negatives"],key=lambda x:x["start"]):
                assert end<=sp["start"]<sp["end"]<=len(row["text"]),f"bad span in {row['id']}"
                value=row["text"][sp["start"]:sp["end"]]
                assert value==value.strip(),f"bad value in {row['id']}"
                if sp["label"] not in ("NEG","PERSON"):
                    values[split].add(value.lower())
                end=sp["end"]
    return {f"{a}&{b}":len(values[a]&values[b]) for a,b in (("train","dev"),("train","test"),("dev","test"))}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",default="data")
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--n-train",type=int,default=28000)
    ap.add_argument("--n-dev",type=int,default=4000)
    ap.add_argument("--n-test",type=int,default=4000)
    ap.add_argument("--template-share",type=float,default=0.15)
    ap.add_argument("--nopii-share",type=float,default=0.10)
    ap.add_argument("--en-share",type=float,default=0.30)
    args=ap.parse_args()
    os.makedirs(args.out,exist_ok=True)
    rng=random.Random(args.seed); seen=set(); seen_values=set(); seen_skeletons=set(); data={}; stats={}
    for split,n in zip(SPLITS,(args.n_train,args.n_dev,args.n_test)):
        data[split]=build(split,n,rng,args,seen,seen_values,seen_skeletons)
    stats["values_shared_between_splits"]=validate(data)
    skeletons={split:{skeleton(row) for row in rows} for split,rows in data.items()}
    stats["test_skeletons_also_in_train"]=len(skeletons["test"]&skeletons["train"])
    for split,rows in data.items():
        with open(os.path.join(args.out,f"{split}.jsonl"),"w",encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row,ensure_ascii=False)+"\n")
        counts=Counter(sp["label"] for row in rows for sp in row["spans"])
        stats[split]={"rows":len(rows),"spans":sum(counts.values()),"rows_without_pii":sum(not row["spans"] for row in rows),"unique_skeletons":len({skeleton(row) for row in rows}),"per_label":{l:counts[l] for l in LABELS},"kind":Counter(row["kind"] for row in rows),"style":Counter(row["style"] for row in rows),"lang":Counter(row["lang"] for row in rows)}
    bio=["O"]+[f"{p}-{label}" for label in LABELS for p in ("B","I")]
    with open(os.path.join(args.out,"labels.json"),"w",encoding="utf-8") as f:
        json.dump({"labels":LABELS,"bio_tags":bio,"status":STATUS,"tier2":TIER2},f,ensure_ascii=False,indent=2)
    with open(os.path.join(args.out,"stats.json"),"w",encoding="utf-8") as f:
        json.dump(stats,f,ensure_ascii=False,indent=2)
    print(json.dumps(stats,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
