# Paderborn University Dataset — mapping tra codice bearing e tipo di danno

Questo file riassume la **classificazione ufficiale** dei bearing codes del benchmark Paderborn University (PU), con distinzione tra:

- bearing sani
- bearing con **danni artificiali**
- bearing con **danni reali** ottenuti con accelerated lifetime tests

> Nota: questa tabella segue la nomenclatura del benchmark ufficiale. Le etichette tipo **minor/severe** usate in alcuni paper successivi **non fanno parte della classificazione ufficiale** del dataset.

---

## Legenda

- **IR** = Inner Ring
- **OR** = Outer Ring
- **S** = Single damage
- **R** = Repetitive damage
- **M** = Multiple damage
- **Extent level** = livello ufficiale di estensione/severità del danno nel benchmark PU

> I casi **combined** sono quelli in cui compaiono danni su più componenti, in particolare i bearing codes **KB23, KB24, KB27** mostrano coinvolgimento di **IR e OR**.

---

## 1) Healthy bearings

| Codice | Stato ufficiale | Run-in period [h] |
|---|---|---:|
| K001 | healthy / undamaged | >50 |
| K002 | healthy / undamaged | 19 |
| K003 | healthy / undamaged | 1 |
| K004 | healthy / undamaged | 5 |
| K005 | healthy / undamaged | 10 |
| K006 | healthy / undamaged | 16 |

---

## 2) Artificially damaged bearings

| Codice | Macro-classe | Sede del danno | Extent level ufficiale | Metodo ufficiale di generazione |
|---|---|---|---:|---|
| KA01 | outer ring fault | OR | 1 | EDM |
| KA03 | outer ring fault | OR | 2 | electric engraver |
| KA05 | outer ring fault | OR | 1 | electric engraver |
| KA06 | outer ring fault | OR | 2 | electric engraver |
| KA07 | outer ring fault | OR | 1 | drilling |
| KA08 | outer ring fault | OR | 2 | drilling | // missing
| KA09 | outer ring fault | OR | 2 | drilling |
| KI01 | inner ring fault | IR | 1 | EDM |
| KI03 | inner ring fault | IR | 1 | electric engraver |
| KI05 | inner ring fault | IR | 1 | electric engraver |
| KI07 | inner ring fault | IR | 2 | electric engraver |
| KI08 | inner ring fault | IR | 2 | electric engraver |

> Nei danni artificiali del benchmark ufficiale si tratta di **single-point damages**.

---

## 3) Real damages from accelerated lifetime tests

| Codice | Macro-classe pratica | Tipo ufficiale di danno | Bearing element | Comb. | Arrangement | Extent lvl | Characteristic |
|---|---|---|---|---|---|---:|---|
| KA04 | outer ring fault | fatigue: pitting | OR | S | no repetition | 1 | single point |
| KA15 | outer ring fault | plastic deformation: indentations | OR | S | no repetition | 1 | single point |
| KA16 | outer ring fault | fatigue: pitting | OR | R | random | 2 | single point |
| KA22 | outer ring fault | fatigue: pitting | OR | S | no repetition | 1 | single point |
| KA30 | outer ring fault | plastic deformation: indentations | OR | R | random | 1 | distributed |
| KB23 | combined (IR + OR), spesso assegnato a inner dominante | fatigue: pitting | IR (+OR) | M | random | 2 | single point |
| KB24 | combined (IR + OR), spesso assegnato a inner dominante | fatigue: pitting | IR (+OR) | M | no repetition | 3 | distributed |
| KB27 | combined (OR + IR), spesso assegnato a outer dominante | plastic deformation: indentations | OR + IR | M | random | 1 | distributed |
| KI04 | inner ring fault | fatigue: pitting | IR | M | no repetition | 1 | single point |
| KI14 | inner ring fault | fatigue: pitting | IR | M | no repetition | 1 | single point |
| KI16 | inner ring fault | fatigue: pitting | IR | S | no repetition | 3 | single point |
| KI17 | inner ring fault | fatigue: pitting | IR | R | random | 1 | single point |
| KI18 | inner ring fault | fatigue: pitting | IR | S | no repetition | 2 | single point |
| KI21 | inner ring fault | fatigue: pitting | IR | S | no repetition | 1 | single point |

---

## 4) Note utili per leggere i codici

- I codici **Kxxx** indicano bearing sani.
- I codici **KAxx** e **KIxx** corrispondono a bearing con danni rispettivamente su **outer ring** e **inner ring** nei casi mostrati dal benchmark.
- I codici **KBxx** nel benchmark ufficiale sono casi **più complessi**, con danni multipli/combined.
- In alcuni paper di fault diagnosis, i casi **KB23/KB24** vengono ricondotti alla classe **inner-ring** e **KB27** alla classe **outer-ring**, in base al danno dominante. Questa però è una **scelta del paper**, non la nomenclatura primaria del benchmark.

---

## 5) Fonti ufficiali per verifica

### Benchmark paper ufficiale del dataset PU

**Lessmeier et al., 2016 — Condition Monitoring of Bearing Damage in Electromechanical Drive Systems by Using Motor Current Signals of Electric Motors: A Benchmark Data Set for Data-Driven Classification**

- PDF ufficiale:  
  https://mb.uni-paderborn.de/fileadmin-mb/kat/PDF/Veroeffentlichungen/20160703_PHME16_CM_bearing.pdf

In particolare:
- **Table 4**: artificial bearings
- **Table 5**: real damaged bearings
- **Table 7**: healthy bearings
- **Table 2**: extent levels

### Sito ufficiale Paderborn Bearing Data Center

- Data sets and download:  
  https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter/data-sets-and-download

- Bearing damage description:  
  https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter/bearing-damage

- Operating conditions:  
  https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter/operating-conditions

