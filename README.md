# Detekcija feromagnetnih čestica na mikroskopskim slikama

Domaći zadatak (OpenCV, 10p): za svaku ulaznu sliku poprečnog presjeka magnetnog prstena
pronaći pojedinačne čestice i upisati po jedan red u izlazni CSV (orijentisani bounding box).

**Autori:** Aleksa Cetkovic 23/24, Seid Babaic 4/24

## Rezultat

`python grade.py gt/ izlaz/` nad priloženim slikama daje **mean_f1 = 0.659** (skala: ≥ 0.65 = 10p).

| Slika | n_pred | n_gt | mean_f1 |
|---|---|---|---|
| V1 | 689 | 737 | 0.7701 |
| V2 | 984 | 913 | 0.7596 |
| V3 | 640 | 463 | 0.4620 |
| V4 | 889 | 858 | 0.7369 |
| V5 | 515 | 399 | 0.5142 |
| V6 | 625 | 558 | 0.7113 |
| **prosjek** | | | **0.6590** |

## Sadržaj repozitorijuma

| Putanja | Opis |
|---|---|
| `detect.py` | kompletna implementacija (jedini fajl s rješenjem) |
| `grade.py` | skripta za ocjenjivanje, data uz zadatak (nepromijenjena) |
| `requirements.txt` | zavisnosti (`opencv-python`, `numpy`) |
| `images/` | ulazne slike V1–V6 (JPG), date uz zadatak |
| `gt/` | referentne ručne anotacije (CSV), date uz zadatak |
| `izlaz/` | **izlazni CSV fajlovi koje `detect.py` proizvodi** na slikama iz `images/` |

## Uputstvo za pokretanje

Zahtijeva Python 3 (testirano sa Python 3.13, OpenCV 5.0.0, NumPy 2.5.3).

```bash
# 1. instalacija zavisnosti
pip install -r requirements.txt

# 2. detekcija: za svaku sliku iz images/ upisuje izlaz/<ime_slike>.csv
python detect.py images/ izlaz/

# 3. (opciono) uz to snima kontrolne slike s ucrtanim konturama i kutijama
python detect.py images/ izlaz/ --overlay overlay/

# 4. ocjenjivanje nad referentnim anotacijama
python grade.py gt/ izlaz/
```

Argumenti `detect.py`: ulazni folder sa slikama (`.jpg`, `.jpeg`, `.png`, `.tif`, `.bmp`),
izlazni folder (kreira se ako ne postoji), opciono `--overlay FOLDER`.
Svaka slika se obrađuje nezavisno, a izlazni fajl ima isto ime kao slika (`V1.jpg` → `V1.csv`).
Obrada svih 6 slika traje oko 3 minute (jedan procesor), jer se za svaku sliku računa više
kandidata podjele.

## Format izlaza

Svaki CSV ima zaglavlje `centroid_x,centroid_y,area_px,major_axis_px,minor_axis_px,orientation_deg`
(razdvajanje zarezom, decimalni znak tačka, UTF-8), jedan red po čestici:

- `centroid_x`, `centroid_y`: centar orijentisanog pravougaonika (x = kolona, y = vrsta),
- `area_px`: stvarni broj piksela koji pripadaju čestici (iz maske, ne iz površine kutije),
- `major_axis_px`, `minor_axis_px`: duža i kraća stranica pravougaonika,
- `orientation_deg`: ugao duže strane od pozitivne x-ose ka pozitivnoj y-osi, u [0, 180).

## Kako rješenje radi

Samo klasična obrada slike (OpenCV + NumPy), bez modela mašinskog učenja.

1. **Maska čestica.** Medijan i Gauss filter, korekcija neravnomjernog osvjetljenja (omjer
   prema lokalnom maksimumu svjetline, jer se osvijetljenost mijenja i unutar jedne slike),
   zatim Otsu prag na crvenom kanalu: bakarne čestice su svijetle u crvenom, a izolacija tamna.
2. **Pukotine između čestica.** Uske tamne linije se uklanjaju iz maske: black-hat filter
   (šira i tanka varijanta) i Hessian filter za mutne doline. Male rupe unutar čestica
   (ogrebotine) se popunjavaju.
3. **Razdvajanje čestica koje se dodiruju.** Marker-kontrolisani watershed. Za svaku sliku se
   pravi više kandidata podjele maske:
   - sjemena iz distance transforma (h-maksimumi), watershed po distanci,
   - ista sjemena, watershed po boji,
   - sjemena s većim pragom `h` (manje dijeljenja), watershed po boji,
   - sjemena iz stabla pragova svjetline: prag se postepeno diže, a komponenta se dijeli samo
     ako joj se time poveća konveksnost (solidnost).

   Susjedni regioni čija granica nije ni uska ni tamna se spajaju (`merge_regions`), da se
   zrna ne cijepaju po ogrebotinama.
4. **Izbor podjele po komponenti.** Za svaku povezanu komponentu maske bira se kandidat čiji su
   regioni u prosjeku najkonveksniji (solidnost ponderisana površinom), uz male prednosti
   pojedinih kandidata (`cbias`, `ebias`).
5. **Izlaz.** Za svaki region (površina ≥ `min_area` = 100 px) računa se `minAreaRect` nad svim
   njegovim pikselima; stranicama se dodaje mali `pad`, a ugao se svodi na [0, 180).

Svi parametri su u rječniku `P` na početku `detect.py`, uz komentare.

## Napomene i ograničenja

- **Podešavanje parametara.** Parametri su birani na ovim 6 slikama (djelimično ručno,
  djelimično automatskom pretragom), uz poređenje s `grade.py`. `detect.py` ne čita
  referentne anotacije: nijedna vrijednost se ne uzima iz `gt/` pri izvršavanju, a `area_px`
  se računa iz maske. Na novim slikama rezultat može biti slabiji.
- **Stabilnost.** Rezultat ne zavisi od jedne vrijednosti: promjena prednosti dodatnog
  kandidata (`ebias`) u opsegu od -0.015 do 0 daje mean_f1 od 0.655 do 0.662.
- **Slabe tačke.** V3 (0.46) i V5 (0.51): krupna spojena zrna s ogrebotinama, gdje je i
  ručna anotacija nepravilna (preklopljene kutije, kutije koje obuhvataju više čestica).
- **Isprobano, a odbačeno** (nije poboljšalo rezultat): otvaranje krupnih regiona prije kutije,
  dijeljenje po solidnosti, segmentacija po drugim bojama (LAB a*, R−B, saturacija),
  adaptivni lokalni prag, spajanje preko slabih pukotina, jedinstveno pravilo po gustini slike.
