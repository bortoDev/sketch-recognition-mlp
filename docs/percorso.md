[🇬🇧 English](journey.md) · [🇮🇹 Italiano](percorso.md)

# Il percorso, passo per passo

Come sono arrivato al modello finale: le fasi, cosa ho visto in ognuna, cosa ho imparato e le scelte pratiche che ho fatto
per stare nei tempi. I numeri sono l'accuratezza sulla validation (media sui seed quando sono più di uno), salvo dove
scrivo "test" (il test nascosto della webapp del corso).

| Invio | Modello | Validation | Test |
|---|---|---|---|
| primo | 2656-192 GELU, fine della fase 4, 40 epoche | 81,2% | 82,26% |
| penultimo | ricetta finale, 560 epoche | 84,9% | 84,98% |
| **ultimo** | **ricetta finale, 720 epoche** | **84,7%** | **85,00%** |

Il baseline del corso era al 70,9%.

![Accuratezza sulla validation lungo il progetto](../img/progress.png)

## 1. Prima misurare il rumore

Il baseline era un solo strato nascosto da 128 neuroni con ReLU, Adam (lr 0,001), 10 epoche, batch 128.
Prima di cambiare qualcosa l'ho lanciato con 5 seed: **70,88% ± 0,37**. Quella variabilità è stata il metro per tutto il resto.

Le regole che ho tenuto per tutto il progetto:

- **lo split train/validation non cambia mai** (seed dello split 42), cambia solo il seed del training (inizializzazione e ordine dei batch);
- **una modifica alla volta** contro lo stesso riferimento, **5 seed** per configurazione (42–46);
- una modifica è reale solo se `(media₁ − media₂) / √(sd₁²/n₁ + sd₂²/n₂) > 2`;
- **decisioni solo sulla validation**; il test solo per gli invii;
- si tiene il modello dell'**epoca migliore**, non dell'ultima.

L'ordine delle fasi andava dalle leve più economiche e fondamentali a quelle più specifiche:
training → architettura → regolarizzazione → augmentation → batch size.
Dentro una fase provavo ogni modifica da sola, poi combinavo solo quelle che passavano il test.

## 2. Fase 1: training (70,9% → 71,9%)

| Modifica | Validation | Rapporto | Esito |
|---|---|---|---|
| lr 0,002 | 71,44% | 2,8 | guadagno |
| lr 0,003 | 70,85% | −0,1 | rumore |
| 30 epoche | 71,62% | 3,9 | guadagno |
| scheduler cosine, 10 epoche | 70,08% | −4,3 | **peggiora** |
| scheduler cosine, 20 epoche | 71,58% | 3,7 | guadagno (anche sulla loss) |
| ReduceLROnPlateau, 20 epoche (4 varianti) | 71,72–71,81% | 4,3–4,6 | guadagno |
| **lr 0,002 + cosine + 15 epoche** | **71,88%** | 5,6 | guadagno su accuratezza e loss |

- **Il cosine con sole 10 epoche era peggio di nessuno scheduler**: abbassava il learning rate prima che la rete arrivasse a convergenza.
- Con 30 epoche l'epoca migliore cadeva sempre tra la 14 e la 18, quindi più epoche da sole non servivano.
- Le varianti di Plateau erano tutte pari entro il rumore. La combinazione con il cosine era l'unica che batteva "30 epoche senza scheduler"
  sia sull'accuratezza sia sulla loss, quindi è diventata il riferimento della fase 2.

## 3. Fase 2: architettura (71,9% → 75,4%)

Ho lavorato in tre passi.

**Esperimenti singoli.** Una rete alla volta, per capire cosa contava.

![Esperimenti singoli](../img/single_experiments.png)

La profondità a larghezza 128 non serviva; la larghezza dava 2–3 punti; la GELU aiutava le reti profonde (+1,4) ma non uno strato largo da solo.
Ogni esperimento però cambiava più cose insieme (forma, dimensione, attivazione), quindi non potevo dire quale contasse. Da qui lo sweep.

**Lo sweep.** 11 forme × 4 budget di parametri (0,3M, 0,6M, 1,2M, 2,4M), dove ogni forma è la stessa rete scalata,
con ReLU, GELU, SiLU ed ELU, più LeakyReLU, Tanh e Sigmoid a 2,4M e 14 reti in più vicine al limite: 224 configurazioni, 5 seed ciascuna, su una T4.

![Forma e profondità](../img/shape_and_depth.png)

- Le forme migliori partono molto larghe e scendono in fretta; 2 e 3 strati si equivalgono, ogni strato dopo il 3° costa circa 0,4 punti.
- Un primo strato stretto è la forma peggiore: l'informazione si perde nel primo strato e lo strato largo dopo serve solo a memorizzare
  (è l'unica forma in cui la val loss minima *peggiora* con più parametri).
- I risultati sulle attivazioni sono nel README (sezione 3).

**Venti seed.** Con 5 seed le migliori reti GELU erano tutte alla pari, quindi ne ho rifatte 15 con 20 seed (230 run).

![Finaliste con 20 seed](../img/twenty_seeds.png)

- Le prime quattro (2272-336-128, 2272-352, 2656-192, 2016-384-128) sono rimaste alla pari, entro 0,11 punti.
- Le due reti con il **seed singolo migliore** erano davvero peggiori in media. Mai scegliere una rete per il suo seed migliore.
- 12 delle 14 reti che avevano già 5 seed sono scese sui 15 nuovi (maledizione del vincitore, README sezione 1).
- Ho preso **2656-192 GELU**: stessa accuratezza della migliore rete a 3 strati, val loss molto più bassa (1,41 contro 1,72), solo 2 strati.

## 4. Fase 3: regolarizzazione (75,4% → circa 77%, 79,1% con uno shift)

Il bersaglio era la sovraconfidenza vista nella fase 2: val loss al minimo all'epoca 3–4, poi quasi raddoppiata.

![Overfitting a forma fissa](../img/overfitting_by_size.png)

Ho provato weight decay con AdamW (0,001–1), dropout (0,1–0,7, anche per strato e sull'ingresso) e label smoothing (0,05–0,2),
da soli e insieme, sulle due finaliste. Cosa è uscito:

- **il dropout frena più del weight decay** (dropout da 0,5 a 0,7: da −1,0 a −1,7 punti; weight decay da 0,3 a 1: da −0,4 a −0,7);
- **il weight decay conta con il training lungo**. In AdamW il decay per passo è lr × wd, quindi con il cosine si spegne a fine training;
- **il label smoothing ha abbassato la val loss da 0,99 a 0,77 a parità di accuratezza**: una calibrazione migliore, non accuratezza da recuperare.
  Ho controllato che le due loss siano misurate con la cross-entropy semplice, quindi i numeri sono confrontabili;
- **tutte le combinazioni buone si fermavano a 76,5–77,1%**: più regolarizzazione chiudeva la distanza train/validation solo togliendo capacità.

L'ultimo passo della fase è stato uno shift di ±2 px: **79,08%**. Con lo shift la train loss sui disegni puliti (0,57) era vicina alla
val loss (0,69): la rete era ormai vicina all'underfitting, un indizio che i freni erano troppo forti.

## 5. Fase 4: augmentation (79,1% → 81,2%, primo invio 82,26%)

- Un'**augmentation forte** (shift ±4, specchio, rotazione ±30°) ha dato 72,7%: −6 punti, con train loss 0,85 e val loss 0,89.
  Crea disegni che nei dati non esistono, e una MLP paga ogni invarianza con la capacità.
- **Freni più bassi**: dropout da 0,5 a 0,3 con 40 epoche ha dato +1,9 punti; da 0,3 a 0,2 quasi niente. L'asse del dropout era esaurito.
- **Rotazione** 0°, ±5° e ±10° stavano in 0,2 punti. La storia dei 4,1° (README sezione 5) ha mostrato che un seed con l'augmentation varia di circa ±0,3.
- **50 epoche non battevano 40.** Con il cosine l'epoca migliore cade sempre vicino alla fine perché il learning rate va a zero:
  questo da solo non vuol dire che servono più epoche. (Più avanti, con un learning rate più basso e un'augmentation più difficile, servivano.)

Primo invio: 2656-192 GELU, weight decay 0,3, dropout 0,2, label smoothing 0,1, shift ±2 + rotazione ±5°, 40 epoche:
**81,2% sulla validation, 82,26% sul test**, 3° nella classifica pubblica in quel momento. Il test era circa 1 punto sopra la validation.

L'analisi degli errori di questo modello è quella da cui è partita la sezione 6 del README: classi facili (giraffa, farfalla, polpo, pesce,
serpente, pecora: F1 0,87–0,93) e difficili (cane 0,63, maiale 0,66, gatto 0,73, coniglio 0,78), tutte confuse tra loro.

## 6. Fase 5 e la ricerca a stadi (81,2% → 82,2%)

La fase 5 (batch size) è stata veloce: batch 64 e batch 256 con learning rate doppio non cambiavano niente.
Ho provato anche la **media dei pesi (SWA)** sulle ultime 10 epoche: 81,12% contro 81,22%, con una loss un po' più bassa. Il cosine fino a zero
porta già la rete in un buon punto, quindi l'ho tenuto.

Con la validation ferma intorno all'81% ho smesso di procedere una fase alla volta e ho lanciato una **ricerca a stadi**, tutta nello stesso registro:

1. **durata del training × dropout**: 80 epoche battevano 40 di +0,76 (rapporto 4,7); 120 epoche erano pari e più lente;
2. **leve singole** contro il nuovo riferimento: cutout 8×8 +0,45, lr 0,0014 +0,38, taglio 0,15 +0,32, scala per asse 10% +0,26.
   La deformazione elastica non aiutava (2 px: −0,87); uno strato singolo più largo (3264) −0,50; uno shift di ±3 px −0,30;
3. **combinazioni** delle vincenti: gli effetti **non si sommavano** (tutte e quattro insieme solo +0,21);
4. **20 seed alle finaliste**: la migliore era **lr 0,0014 + taglio 0,15 + cutout**, 82,22% ± 0,15, vincente su 14 seed su 14.
   Sui seed nuovi il cutout da solo è sceso da +0,45 a +0,10: di nuovo la maledizione del vincitore;
5. **pulizia delle etichette**: togliere i 200 disegni del training con le etichette più sospette (punteggio fuori fold) è costato 0,23 punti.
   Guardandoli, la maggior parte erano difficili ma corretti; solo circa 10–15 su 20.000 erano davvero sbagliati.

## 7. Il cutout guidato dall'occlusione

L'esperimento completo è nel README (sezione 6). Qualche dettaglio:

- Il quadrato si sceglie fra le 49 posizioni di una griglia a passo 4 pixel. Contano solo le posizioni che toccano il tratto (pixel > 0,1),
  e il quadrato cade a caso fra il 10% in cui cancellare fa salire di più la loss.
- L'occlusione si misura sulla rete del momento, in modalità valutazione, a ogni batch. Costa circa 49 passaggi in avanti in più per disegno.
- I numeri casuali per la posizione vengono da un generatore a parte, così il resto dell'augmentation resta identico alla run con il
  cutout casuale e lo stesso seed: il confronto è pulito.
- La robustezza è misurata con lo stesso tipo di disturbo su cui si allena il cutout, quindi è una misura favorevole.

![Dove deve cadere il cutout](../img/cutout_location.png)

![Anteprima dell'augmentation](../img/augmentation.png)

## 8. Training lungo e modello finale (82,2% → 84,7%)

![Durata del training](../img/training_length.png)

- Con la stessa ricetta l'accuratezza continuava a salire con le epoche: 80 → 82,2%, 360 → 83,6%, 1000 → 84,1%, con guadagni più piccoli dopo circa 480.
- Il cutout guidato dall'occlusione aggiungeva +0,3 a 120 epoche e +0,6 a 360 epoche.
- Provati senza guadagno a 240–360 epoche: scala per asse, dropout 0,3, label smoothing 0,2, SiLU, due quadrati più piccoli.
- **SAM** (ρ = 0,05) è stata l'ultima aggiunta. Nella mia prova a 420 epoche dava 84,64% contro 84,48% con lo stesso seed: dentro il rumore.
  È nel modello finale perché la run migliore lo aveva, non perché ho dimostrato che aiuta.
- Gli ultimi due invii: 560 epoche (84,9% validation, 84,98% test) e 720 epoche (84,7%, **85,00%**). La differenza è rumore.
- Una media di 5 modelli dava 84,50% contro 84,22% di uno solo: anche più reti insieme arrivano più o meno allo stesso tetto.

![Curve di training della run finale](../img/training_curves.png)

## 9. Dove sbaglia il modello finale

![Matrice di confusione](../img/confusion_matrix.png)

Cane/maiale (91 errori), gatto/cane (69), gatto/maiale (66), maiale/pecora (53), gatto/coniglio (53): quasi tutti gli errori sono tra animali a
quattro zampe disegnati come faccia con le orecchie o come corpo di profilo. La classe dipende da un piccolo dettaglio locale, e una MLP non ha
strumenti per concentrarsi su di esso. Una parte dell'errore non si può correggere: disegni ambigui ed etichette sbagliate.

![Errori più sicuri](../img/most_confident_errors.png)

## 10. Gestire tempo e macchine

Tutto questo è successo in circa due settimane, insieme agli altri corsi.

- **Colab**: CPU (Intel Xeon e AMD EPYC) e GPU T4. Uno Xeon faceva circa 330 epoche all'ora; le sessioni cadevano dopo qualche ora.
- **Il mio portatile** (Ryzen 7 con Radeon 780M integrata): le build di anteprima di ROCm per Windows arrivavano a circa 3.000 epoche all'ora
  con 4 processi, la sola CPU a circa 1.700. DirectML l'ho scartato: `affine_grid` dava numeri sbagliati e `grid_sample` tornava sulla CPU.
- **Un registro per tutto** (un foglio di calcolo, esportato in `experiments/registry.csv`): ogni run con configurazione, seed, dispositivo e curve.
  Rifiutava una run se il codice non corrispondeva al suo id, e permetteva a uno sweep di ripartire da dove si era fermato, su qualsiasi macchina.

Cose che si sono rotte, e cosa ho cambiato:

- **Su Windows `os.rename` non fa da lucchetto**: due processi potevano "vincere" lo stesso file. Sono passato a file di lock creati con `O_CREAT | O_EXCL`.
- **Una gara tra la lettura del registro e quella delle prenotazioni** ha fatto girare 8 run due volte. Leggere prima le prenotazioni l'ha risolta.
- **Colab ha dato un modello di CPU diverso** in una sessione nuova, e uno sweep è ripartito da zero, perché i risultati si filtrano per dispositivo.
  Da allora, prima di rilanciare: controllare il dispositivo e la lista dei seed ancora da fare.
- **Ho cambiato un'impostazione senza rieseguire la sua cella** e ho ottenuto una run senza rotazione. Da allora le impostazioni stanno in una cella sola,
  e le stampo prima di ogni run.

## 11. Cosa mi porto via

- Misurare il rumore prima dell'effetto, e usare più seed per scegliere che per scartare.
- Scegliere la migliore tra tante candidate vuol dire scegliere anche la fortuna: controllare le vincitrici su seed nuovi.
- Una loss che sale con un'accuratezza che sale è sovraconfidenza, non un modello peggiore.
- L'augmentation non sono dati gratis: per una rete senza invarianze incorporate ogni invarianza costa capacità.
- Prima di guidare un'augmentation con una mappa di importanza, controllare che la mappa misuri quello che fa l'augmentation.
- Un compito di training più difficile può aver bisogno di molte più epoche prima di ripagare.
- L'ingegneria fa parte della ricerca: un registro che rifiuta le run incoerenti mi ha evitato diverse conclusioni sbagliate.

Il diario originale delle fasi 1–3, con tutte le tabelle, è in [diario-fasi-1-3.md](diario-fasi-1-3.md).
