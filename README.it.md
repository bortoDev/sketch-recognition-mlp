<p align="center">
  🇬🇧 <a href="README.md">English</a> · 🇮🇹 <b>Italiano</b>
</p>

# Riconoscimento di disegni con una semplice MLP

Un modello che riconosce l'animale in un disegno fatto a mano 28×28 (Quick, Draw!, 10 animali), usando solo strati completamente connessi.
L'ho costruito come compito universitario per un corso di Machine Learning (2026). Il modello è stato valutato su un test set nascosto.

| | Accuratezza validation | Accuratezza test |
|---|---|---|
| Baseline di partenza (128 ReLU, 10 epoche) | 70,9% | – |
| Primo invio (fine delle fasi) | 81,2% | 82,26% |
| **Modello finale** | **84,7%** | **85,00%** (5° nella classifica pubblica; 1°: 86,02%) |

## I vincoli

Il modello doveva essere un semplice perceptron multistrato:

- **solo `nn.Sequential` con strati `nn.Linear`**, un'attivazione standard dopo ogni strato nascosto (opzioni di default) e dropout facoltativo.
  Niente convoluzioni, niente BatchNorm, niente moduli personalizzati;
- **al massimo 2.600.000 parametri** e un file esportato da **10 MiB**;
- input: i 784 pixel divisi per 255; output: 10 logit;
- un numero limitato di invii al test nascosto.

Senza convoluzioni la rete vede un disegno come 784 numeri scollegati. Tutto quello che una CNN ha gratis (un gatto spostato è
sempre un gatto, un dettaglio è un gruppo di pixel vicini) una MLP lo deve imparare, e lo paga in parametri.
Quasi tutto quello che segue nasce da qui.

![Esempi di disegni](img/samples.png)

## 1. Misurare il rumore prima dell'effetto

Due run della stessa configurazione con seed diversi differivano di 0,3–0,4 punti, e molte modifiche che volevo provare valevano
meno di così. Quindi, prima di cambiare qualcosa, ho lanciato il baseline con 5 seed e ho fissato una regola:
**una modifica alla volta, 5 seed per configurazione, e un effetto è reale solo se la differenza supera di 2 volte il suo
errore standard** (`(media₁ − media₂) / √(sd₁²/n₁ + sd₂²/n₂) > 2`). Cinque seed per scartare una modifica, venti per scegliere tra finalisti.

Cosa ho imparato:

- **Con 5 seed la regola vede circa 0,44 punti; con 20 seed circa 0,22.** Metà dei "miglioramenti" che vedevo con un seed sparivano con cinque.
- **La maledizione del vincitore esiste.** Ho scelto 14 finaliste perché erano in alto con i seed 42–46. Su 15 seed nuovi,
  12 sono scese: scegliere la migliore tra tante candidate sugli stessi seed vuol dire scegliere anche un po' di fortuna.
  Più avanti è successo di nuovo: il cutout da solo sembrava valere +0,45 punti, e sui seed nuovi valeva +0,10.
- **L'hardware cambia i numeri.** A parità di configurazione e seed, una CPU AMD dava in media +0,33 punti rispetto a una
  Intel Xeon, e una GPU T4 −0,22: la stessa grandezza degli effetti che misuravo. Per questo ogni confronto è a coppie di stesso seed *e* stesso dispositivo.

![Maledizione del vincitore](img/winners_curse.png)

## 2. La loss saliva mentre l'accuratezza saliva

Nella fase di architettura la val loss toccava il minimo all'epoca 3–4 e poi quasi raddoppiava, mentre l'accuratezza sulla
validation continuava a salire fino all'epoca 10–15. La mia prima lettura era "overfitting, il modello peggiora", ma l'accuratezza diceva il contrario.

![Sovraconfidenza e come si corregge](img/overconfidence.png)

- Senza regolarizzazione la train loss va quasi a 0 e la val loss sale da 0,85 a 1,49, mentre l'accuratezza sale ancora fino al 75,2%.
- Con weight decay, dropout e label smoothing la val loss resta piatta a 0,75 e l'accuratezza arriva al 76,8%.
- **Il label smoothing da solo ha abbassato la val loss da 0,99 a 0,77 senza cambiare l'accuratezza.**
- A parità di accuratezza, le reti a 2 strati hanno una val loss molto più bassa di quelle a 3 strati (1,41 contro 1,72).

La rete diventava **sovraconfidente**: le risposte sbagliate diventavano sempre più sicure, quindi la loss saliva, mentre l'ordine
delle classi continuava a migliorare, quindi l'accuratezza saliva. Una parte della distanza nella loss era calibrazione, non accuratezza persa.
Da lì ho deciso sull'accuratezza (la metrica della classifica) e ho usato la loss come segnale d'allarme.

## 3. Come si comportano le funzioni di attivazione

Uno sweep di **11 forme di rete × 4 budget di parametri (0,3M–2,4M) × 4 attivazioni**, 5 seed ciascuna, più LeakyReLU, Tanh e
Sigmoid a 2,4M: 224 configurazioni.

![Funzioni di attivazione per budget di parametri](img/activations_by_budget.png)

- **La GELU guadagna di più dai parametri in più**: +0,55 punti a ogni raddoppio, contro circa +0,4 di ReLU e SiLU e +0,09 dell'ELU.
- **La SiLU è migliore sulle reti piccole**: a 0,3M batte la GELU su 10 forme su 11 (t appaiato, p = 0,025). Da 1,2M è davanti la GELU.
- **In una rete profonda e stretta (8 strati uguali) la classifica cambia**: l'ELU è la migliore fino a 1,2M, la ReLU perde circa 2 punti,
  e la Sigmoid non impara proprio (10%, il caso).

Senza normalizzazione conta come il segnale attraversa tanti strati. La ReLU restituisce 0 per ogni ingresso negativo, quindi alcuni
neuroni possono smettere di imparare; l'ELU tiene le attivazioni più vicine allo zero in media; la derivata della sigmoide vale al
massimo 0,25, e dopo 8 strati il gradiente è moltiplicato al massimo per 0,25⁸ ≈ 0,00002. Perché la SiLU vinca sulle reti piccole
per me è ancora solo un'osservazione: non ho una spiegazione sicura.

## 4. Conta la larghezza, non la profondità

| Strati nascosti (primo strato 2656, ~2,6M parametri, GELU) | Accuratezza validation |
|---|---|
| 2 (2656-192) | 75,36% |
| 3 | 75,32% |
| 4 | 74,88% |
| 5 | 74,52% |
| 6 | 74,09% |

- **2 e 3 strati si equivalgono; dal 4° strato in poi ogni strato costa circa 0,4 punti.**
- Le forme migliori partono tutte con uno strato molto largo (2000–2700 neuroni). **Comprimere subito l'ingresso è la scelta peggiore**:
  un primo strato stretto (352 → 5760) è ultimo a ogni budget.

Un primo strato largo estrae tante feature dai 784 pixel, e uno o due strati bastano per combinarle.
Gli strati in più aggiungevano soprattutto sovraconfidenza. La rete finale è `784 → 2656 → 192 → 10`.

## 5. L'augmentation non sono dati gratis

Il professore aveva detto che l'augmentation vale circa 10 punti. Con la regolarizzazione ero al 77%, quindi mi aspettavo circa 87%.
Un'augmentation forte (shift ±4 px, specchio orizzontale, rotazione ±30°) invece **ha fatto perdere 6 punti** (72,7% contro 78,9%),
con train e val loss quasi uguali (0,85 contro 0,89): la rete era in underfitting.

Provando una modifica alla volta:

- **con l'augmentation la regolarizzazione era troppo forte**: abbassare il dropout da 0,5 a 0,3 (e allenare 40 epoche invece di 30) ha dato circa +2 punti;
- **augmentation e regolarizzazione si sovrappongono**: combattono tutte e due l'overfitting, quindi i guadagni non si sommano. Una parte dei 10 punti l'avevo già presa;
- **l'augmentation al volo non aggiunge informazione**: ogni epoca vede sempre 20.000 disegni. Insegna solo delle invarianze, e una MLP
  le paga in parametri, che hanno un tetto;
- **aiutano solo le trasformazioni realistiche**: un animale specchiato nella validation non c'è.

Una lezione sul rumore: volevo una rotazione più piccola di 5°. Un punto al bordo del disegno (raggio 14 px) si sposta di circa r·θ,
quindi ho scelto 4,1° per avere esattamente 1 px invece di 1,2 px. Il risultato è passato da 81,22% a 80,62%. Una differenza di
0,2 px non può valere 0,6 punti: era il rumore dell'augmentation casuale su un seed. Da lì non mi sono più fidato di un seed solo con l'augmentation.

## 6. Dove guarda il modello, e dove deve cadere il cutout

È la parte che ho trovato più interessante, e l'idea è mia.
Dall'analisi degli errori, molti dipendevano da un piccolo dettaglio: orecchie, muso, coda. Il cutout casuale (cancellare un quadrato 8×8)
spesso cancella solo lo sfondo. Quindi dove deve cadere il quadrato? Cancellare il dettaglio più importante poteva costringere la rete a
usare altri indizi; proteggerlo poteva tenere pulito il segnale di training.

Prima serviva "il quadrato più importante". Sul modello finale e su tutti i 5.000 disegni della validation ho confrontato due metodi sugli
stessi 49 quadrati: l'**occlusione** (cancello il quadrato e misuro quanto sale la loss) e la **salienza del gradiente** (|∂loss/∂pixel × pixel|).

![Dove guarda il modello: occlusione contro gradiente](img/occlusion_vs_gradient.png)

- **Scelgono lo stesso quadrato solo nel 10% dei disegni** (a caso: 2,8%; quadrati sovrapposti: 43%). Il gradiente descrive una variazione
  piccolissima di un pixel; l'occlusione descrive una parte che sparisce davvero, ed è quello che fa il cutout. Quindi qui il gradiente è una cattiva guida.
- **Una MLP è fragile alla perdita di un dettaglio**: nell'82% degli errori, cancellare un quadrato cambia la risposta, e nel 51% la rende giusta.

Poi l'esperimento: stessa ricetta e stessi seed, cambia solo la posizione del cutout (5 seed, a coppie sullo stesso seed e dispositivo, 80 epoche):

| Dove cade il quadrato | Accuratezza rispetto al casuale | Accuratezza con il quadrato più importante cancellato |
|---|---|---|
| a caso (riferimento) | – | 34,9% |
| sempre sul tratto | −0,17 | 37,1% |
| **sul quadrato più importante, per occlusione** | **−0,02** | **39,7%** |
| sul quadrato più importante, per gradiente | −0,92 | 42,9% |
| lontano dai quadrati importanti, per gradiente | −0,22 | 19,6% |

- Cancellare il quadrato indicato dal gradiente dava il modello più robusto, ma costava quasi un punto di accuratezza.
- Proteggere i quadrati importanti dimezzava la robustezza.
- **L'occlusione teneva l'accuratezza e dava +5 punti di robustezza.**

A 80 epoche l'occlusione non dava guadagno di accuratezza. Con un training più lungo sì: **+0,3 punti a 120 epoche e +0,6 a 360 epoche**,
con tutti e 5 i seed dalla stessa parte in entrambi i casi. Un compito più difficile ha bisogno di più tempo per ripagare. Per questo il
modello finale usa il cutout guidato dall'occlusione e 720 epoche.

## Altre cose che ho imparato

- **Allungare il training è stata la leva più grande alla fine**: con la stessa ricetta, 80 epoche davano 82,2% e 360 epoche 83,6%, poi i guadagni diventavano piccoli (84,1% a 1000).
- **La media dei pesi (SWA) non ha battuto il cosine fino a zero** (81,12% contro 81,22%): il cosine porta già la rete vicino al fondo della valle.
- **Le "etichette sbagliate" erano quasi tutte giuste.** Togliere i 200 disegni più sospetti è costato 0,2 punti; la maggior parte erano difficili ma corretti (facce di cane con orecchie a punta, conigli che sembrano cani).
- **Gli errori che restano** sono tra cinque animali a quattro zampe disegnati come faccia o di profilo: cane/maiale, gatto/cane, gatto/maiale, maiale/pecora, gatto/coniglio. Per cane e maiale precision e recall sono bassi insieme: è confusione, non sbilanciamento. Il passo naturale successivo sarebbe una CNN: il dettaglio che decide è piccolo e locale.
- **Una media di 5 modelli dava solo +0,3** (e comunque non era ammessa): il tetto per questo tipo di rete su questi dati è più o meno lì.

## Il modello finale

- **Rete**: `784 → 2656 → 192 → 10`, GELU, dropout 0,2 dopo ogni attivazione; 2.597.034 parametri, 9,91 MiB.
- **Training**: AdamW (lr 0,0014, weight decay 0,3), scheduler cosine fino a zero, label smoothing 0,1, SAM (ρ = 0,05),
  batch 128, 720 epoche sui 20.000 disegni di training; si tiene il checkpoint con la validation migliore (epoca 600).
- **Augmentation**: shift ±2 px, rotazione ±5°, taglio ±0,15, e un cutout 8×8 su metà dei disegni, posizionato fra il 10% dei
  quadrati più importanti secondo l'occlusione sulla rete del momento.
- **Risultato**: 84,70% sulla validation, 85,00% sul test nascosto, macro F1 ≈ accuratezza.

## Metodo

- **Cinque fasi in un ordine fisso**, dalle leve più economiche a quelle più specifiche: training → architettura → regolarizzazione →
  augmentation → batch size. Poi una ricerca a stadi (leve singole, combinazioni, 20 seed alle finaliste) quando la validation si è fermata a circa 81%.
- **Un registro per ogni run**: 2.553 run e circa 84.000 epoche, con configurazione, seed, dispositivo e curve per epoca.
  Il registro rifiutava una run se il codice non corrispondeva al suo id. È incluso in `experiments/registry.csv`.
- **Più macchine insieme**: CPU e GPU T4 di Colab e la GPU Radeon integrata del mio portatile con ROCm (4 processi, circa 3.000 epoche
  all'ora). I processi condividevano il registro tramite file di lock e riprendevano dai checkpoint.

Tutta la storia, passo per passo e con tutti i numeri: [docs/percorso.md](docs/percorso.md).

## La repository

```
notebook/sketch_recognition_mlp.ipynb   notebook di training del modello finale (commenti in italiano)
model/model.safetensors                 pesi del modello consegnato
experiments/registry.csv                tutte le 2.553 run registrate, con le curve per epoca (guida alle colonne: experiments/README.md)
analysis/                               script che rifanno i grafici dal registro e l'analisi dell'occlusione
docs/percorso.md                        tutto il processo, passo per passo (inglese: docs/journey.md)
img/                                    grafici e analisi degli errori
```

Per eseguire il notebook: aprirlo in Colab o in locale con PyTorch. La prima cella scarica il dataset e la libreria fornita con il compito.
La run completa (720 epoche con cutout guidato dall'occlusione) è lunga; con `EPOCHS = 5` si controlla che tutto funzioni.
Per rifare i grafici: `python analysis/registry_figures.py` e `python analysis/where_the_model_looks.py --data quickdraw-dataset.npz`.

## Crediti

Il notebook di partenza, la libreria di export e la webapp di valutazione sono stati forniti con il compito.
Le modifiche e le analisi descritte qui sono un mio lavoro.

**Dataset:** [Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) di Google, CC BY 4.0. Nella repository non ci sono
dati; le immagini in `img/` mostrano alcuni disegni come esempio.
