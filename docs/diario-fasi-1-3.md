[🇬🇧 English: journey.md](journey.md) · [🇮🇹 Italiano: percorso.md](percorso.md)

# Diario degli esperimenti: fasi 1–3

Questo è il diario che ho scritto durante il lavoro, lasciato quasi com'era. Copre il metodo, la Fase 1 (training), la Fase 2 (architettura) e l'impostazione della Fase 3 (regolarizzazione).
La storia completa, fino al modello finale, è in [percorso.md](percorso.md).

Alcuni grafici delle prime prove (curve dei singoli esperimenti della Fase 1) non sono inclusi.

I grafici hanno le etichette in inglese. Nomi delle forme di rete usati nei grafici:

| Nel testo | Nei grafici |
|---|---|
| singolo | single |
| costante ×2, ×4, ×8 | constant ×2, ×4, ×8 |
| imbuto ripido | steep funnel |
| imbuto dolce | gentle funnel |
| imbuto lungo | long funnel |
| rombo | diamond |
| clessidra | hourglass |
| espansione | expanding |
| ingresso stretto | narrow input |

Tutte le run dalla Fase 2 in poi sono nel registro [experiments/registry.csv](../experiments/registry.csv).

---|---|
| singolo | single |
| costante ×2, ×4, ×8 | constant ×2, ×4, ×8 |
| imbuto ripido | steep funnel |
| imbuto dolce | gentle funnel |
| imbuto lungo | long funnel |
| rombo | diamond |
| clessidra | hourglass |
| espansione | expanding |
| ingresso stretto | narrow input |

Tutte le run dalla Fase 2 in poi sono nel registro [experiments/registry.csv](../experiments/registry.csv).

---

### Metodo sperimentale
L’obiettivo è migliorare il baseline (1 strato nascosto da 128 neuroni, ReLU, Adam con lr 0.001, 10 epoche, batch 128) restando sotto i 2,6 milioni di parametri e i 10 MiB. Per farlo procedo per esperimenti: a ogni esperimento cambio una sola cosa rispetto al riferimento, misuro l’effetto e decido se tenerla.

Per rendere i confronti corretti tengo fisse alcune cose:

- **Split dei dati:** SPLIT_SEED resta sempre 42, quindi il validation set è lo stesso in tutti gli esperimenti. Cambio solo SEED, che decide l’inizializzazione dei pesi e l’ordine dei batch.
- **Seed:** quando ripeto una configurazione su più seed uso sempre quelli da 42 a 46, gli stessi del baseline.
- **Validation:** prendo tutte le decisioni guardando solo la validation. Il test lo guardo solo alla fine, con il modello finale.

#### Ordine delle modifiche
Provo le modifiche in cinque fasi, dalla più alla meno redditizia:

1. **Training:** learning rate, ottimizzatore (AdamW), scheduler e numero di epoche. Costano poco e tutto il resto si appoggia su un training fatto bene.
2. **Architettura:** numero di strati, neuroni per strato e funzione di attivazione, tenendo d’occhio il numero di parametri.
3. **Regolarizzazione:** dropout e weight decay. Le provo dopo l’architettura perché una rete più grande tende di più all’overfitting, ed è lì che la regolarizzazione serve.
4. **Data augmentation:** piccole traslazioni e rotazioni dei disegni, solo sul training set.
5. **Batch size:** per ultimo, perché interagisce con il learning rate.

#### Procedimento a fasi
All’interno di ogni fase provo ogni modifica da sola, sempre rispetto allo stesso riferimento, così so con certezza quale modifica ha prodotto quale effetto. Le alternative per la stessa cosa, come due scheduler diversi, non le combino: tengo la migliore. 

Alla fine della fase provo le combinazioni delle modifiche che hanno superato il test di significatività. Due modifiche che funzionano da sole non è detto che funzionino anche insieme: possono sommarsi, ma una può anche annullare il guadagno dell’altra. Per saperlo provo tutte le combinazioni possibili. Il riferimento e le modifiche singole li ho già provati, quindi mi mancano solo le combinazioni:

- **con 2 modifiche vincenti (A e B):** serve un solo esperimento in più, A+B;
- **con 3 modifiche vincenti (A, B e C):** ne servono quattro, A+B, A+C, B+C e A+B+C.

In pratica è un piccolo piano fattoriale sulle modifiche vincenti della fase. La combinazione migliore diventa il riferimento per la fase successiva. Se nessuna combinazione supera la modifica singola migliore con lo stesso test di significatività, tengo solo quest’ultima. Alla fine confronto la configurazione finale con il baseline originale, con lo stesso test.
Visto che il tempo a disposizione non è abbastanza per fare tutti i test possibili se diventano molte le modifiche accettate, allora procedo in modo discrezionale e decido personalmente, in base a ciò che si può intuire dai test, quali modifiche testare insieme.
#### Limite
Combinando le modifiche a fine fase vedo se quelle della stessa fase si sommano o si ostacolano. Non vedo invece le interazioni tra fasi diverse: una modifica scartata nella fase di training potrebbe funzionare con l’architettura scelta dopo. Per misurarle servirebbe un piano fattoriale su tutte le modifiche, con molti più run.
### misurazione del rumore iniziale 
Per prima cosa setto uno standard per verificare se i miglioramenti che otterrò dalle modifiche saranno significativi o solo parte del rumore.
Per farlo lancio il baseline (modello base) 5 volte con seed diversi e misuro val_acc e val_loss, per poi calcolare la media e la deviazione standard dei rispettivi valori.
* **val_acc_mean:** è il riferimento a cui confronto ogni modifica.
* **val_acc_sd:** è il rumore di una singola run. Non la uso come soglia diretta, ma per calcolare il margine di errore del confronto tra due medie.
* **val_loss_mean:** è il livello di errore del baseline; una modifica è buona se lo abbassa in modo significativo.
* **val_loss_sd:** è il rumore della loss, usato come sopra.

Da specificare che anche nel baseline si terrà conto dell'epoca migliore e non dell'ultima

| SEED | val_acc | val_loss |
| ---- | ------- | -------- |
| 42   | 70.8%   | 0.931    |
| 43   | 71.2%   | 0.928    |
| 44   | 70.9%   | 0.924    |
| 45   | 71.2%   | 0.919    |
| 46   | 70.3%   | 0.937    |
dai dati raccolti calcolo:
- **Media:** x̄ = (x₁ + x₂ + x₃ + x₄ + x₅) / n
- **Deviazione standard:** s = √\[ Σ(xᵢ − x̄)² / (n − 1) ]

|        | val_acc    | val_loss |
| ------ | ---------- | -------- |
| Media  | 70,88%     | 0.928    |
| StdDev | 0.37 punti | 0.0068   |

### Come decido se una modifica funziona davvero

Ogni volta che alleno il modello il risultato cambia un po' anche se non tocco niente, solo perché il seed è diverso. Per questo non posso fidarmi di un singolo numero: un valore più alto potrebbe essere solo fortuna.

Per capire se un miglioramento è vero confronto due cose:

1. **Quanto è migliorato il modello:** la differenza tra la media della modifica e la media del riferimento.
2. **Quanto potrebbe essere dovuta al caso:** il margine di errore di quella differenza. È piccolo se i risultati dei seed sono tutti vicini tra loro, grande se oscillano molto.

Divido la prima per la seconda:

- **Miglioramento / margine di errore > 2:** il miglioramento è molto più grande di quanto il caso possa spiegare, quindi lo considero reale e tengo la modifica.
- **Rapporto sotto 2:** il miglioramento potrebbe essere solo fortuna, quindi non lo considero dimostrato.

**Come calcolo il margine di errore:**
margine = √( sd_riferimento² / n + sd_modifica² / n )
dove sd è la deviazione standard dei 5 seed di ciascuna configurazione e n = 5 è il numero di seed.

**Esempio (learning rate 0.002):**
- Miglioramento: 71,44 − 70,88 = 0,56 punti
- Margine di errore: √(0,37²/5 + 0,25²/5) = 0,20 punti
- Rapporto: 0,56 / 0,20 = 2,8, che è sopra 2, quindi il miglioramento è reale.

Faccio lo stesso ragionamento sulla val_loss, con la differenza che qui un miglioramento significa un valore più basso.

**Regola di decisione:** ogni esperimento si fa sempre con 5 seed (42-46) e il confronto è tra le medie. Decide la val_acc, perché è la metrica della classifica: se il rapporto è sopra 2 tengo la modifica, altrimenti la scarto. La val_loss serve come controllo: una modifica che migliora l'accuracy ma peggiora la loss in modo evidente la guardo con più cautela. Una modifica che supera il test è vincente; il riferimento cambia solo a fine fase, con la combinazione migliore. 
### Fase 1: Training
In questa fase provo le modifiche che riguardano il modo in cui il modello viene allenato. 
baseline: lr 0.001, 10 epoche, nessuno scheduler.

- **Learning rate
- **Numero di epoche
- **Scheduler:** CosineAnnealingLR e ReduceLROnPlateau, che abbassano il learning rate durante il training. 

Alla fine della fase provo le combinazioni delle modifiche vincenti. AdamW non lo provo qui: senza weight decay è identico ad Adam, quindi lo provo nella fase 3, insieme alla regolarizzazione.
#### Esperimento 1: learning rate 0.002

| SEED | val_acc | val_loss |
| ---- | ------- | -------- |
| 42   | 71.3%   | 0.929    |
| 43   | 71.8%   | 0.920    |
| 44   | 71.3%   | 0.924    |
| 45   | 71.6%   | 0.915    |
| 46   | 71.2%   | 0.927    |

|        | val_acc    | val_loss |
| ------ | ---------- | -------- |
| Media  | 71,44%     | 0.923    |
| StdDev | 0.25 punti | 0.0056   |

**Confronto**

|          | Differenza | Margine di errore | Rapporto | Verdetto |
| -------- | ---------- | ----------------- | -------- | -------- |
| val_acc  | +0,56      | 0,20              | 2,8      | guadagno |
| val_loss | −0,005     | 0,004             | 1,2      | rumore   |

#### Esperimento 2: Learning rate 0.003
| SEED | val_acc | epoca val_acc | val_loss | epoca val_loss |
| ---- | ------- | ------------- | -------- | -------------- |
| 42   | 71.0%   | 4            | 0.928    | 4             |
| 43   | 71.3%   | 5            | 0.927    | 5             |
| 44   | 70.4%   | 7            | 0.923    | 4             |
| 45   | 70.9%   | 7            | 0.911    | 5             |
| 46   | 70.6%   | 6            | 0.945    | 5             |

|        | val_acc    | val_loss |
| ------ | ---------- | -------- |
| Media  | 70,85%     | 0.9268   |
| StdDev | 0.35 punti | 0.0124   |

**Confronto**

|          | Differenza | Margine di errore | Rapporto | Verdetto |
| -------- | ---------- | ----------------- | -------- | -------- |
| val_acc  | −0,03      | 0,23              | −0,1      | rumore |
| val_loss | −0,0012    | 0,0063            | 0,2      | rumore |

#### Esperimento 3: epoche 30
| SEED | val_acc | epoca val_acc | val_loss | epoca val_loss |
| ---- | ------- | ------------- | -------- | -------------- |
| 42   | 71.5%   | 17            | 0.923    | 12             |
| 43   | 71.6%   | 17            | 0.928    | 8             |
| 44   | 71.9%   | 18            | 0.906    | 11             |
| 45   | 71.8%   | 15            | 0.919    | 9             |
| 46   | 71.4%   | 14            | 0.926    | 11             |

|        | val_acc    | val_loss |
| ------ | ---------- | -------- |
| Media  | 71,62%     | 0.9203   |
| StdDev | 0.21 punti | 0.0086   |

**Confronto**

|          | Differenza | Margine di errore | Rapporto | Verdetto |
| -------- | ---------- | ----------------- | -------- | -------- |
| val_acc  | +0,74      | 0,19              | 3,9      | guadagno |
| val_loss | −0,0077    | 0,0049            | 1,6      | rumore |

_Osservazione_
Il risultato migliore si ottiene tra l'epoca 14 e la 18, quindi ne basterebbero 20 per ottenere lo stesso risultato, ma è interessante notare come la loss function inizi a salire vertiginosamente e allo stesso tempo aumentano le fluttuazioni della accuracy function.

#### Esperimento 4: CosineAnnealingLR
**CosineAnnealingLR** abbassa il learning rate seguendo un piano fisso, deciso prima di cominciare: scende gradualmente da 0.001 a quasi 0 lungo tutte le epoche, qualunque cosa succeda durante il training.

| SEED | val_acc | epoca val_acc | val_loss | epoca val_loss |
| ---- | ------- | ------------- | -------- | -------------- |
| 42   | 69.9%   | 9            | 0.955    | 10             |
| 43   | 70.1%   | 9            | 0.946    | 9             |
| 44   | 70.4%   | 9            | 0.937    | 10             |
| 45   | 69.9%   | 8            | 0.951    | 10             |
| 46   | 70.1%   | 10            | 0.950    | 10             |

|        | val_acc    | val_loss |
| ------ | ---------- | -------- |
| Media  | 70,08%     | 0.9477   |
| StdDev | 0.19 punti | 0.0070   |

**Confronto**

|          | Differenza | Margine di errore | Rapporto | Verdetto |
| -------- | ---------- | ----------------- | -------- | -------- |
| val_acc  | −0,80      | 0,19              | −4,3      | peggiora |
| val_loss | +0,0197    | 0,0044            | −4,5      | peggiora |

_Osservazione_
Si può notare dal grafico che la loss function non ha ancora iniziato a salire quindi potrebbe esserci ancora margine di miglioramento e sarebbe da testare con epoche più lunghe.

Riprovo lo stesso però con 20 epoche

| SEED | val_acc | epoca val_acc | val_loss | epoca val_loss |
| ---- | ------- | ------------- | -------- | -------------- |
| 42   | 71.5%   | 17            | 0.916    | 17             |
| 43   | 71.7%   | 18            | 0.917    | 17             |
| 44   | 71.8%   | 16            | 0.908    | 17             |
| 45   | 71.6%   | 15            | 0.910    | 20             |
| 46   | 71.2%   | 15            | 0.919    | 18             |

|        | val_acc    | val_loss |
| ------ | ---------- | -------- |
| Media  | 71,58%     | 0.9138   |
| StdDev | 0.22 punti | 0.0045   |

**Confronto**

|          | Differenza | Margine di errore | Rapporto | Verdetto |
| -------- | ---------- | ----------------- | -------- | -------- |
| val_acc  | +0,70      | 0,19              | 3,7      | guadagno |
| val_loss | −0,0142    | 0,0037            | 3,9      | guadagno |

#### Esperimento 5: ReduceLROnPlateau(factor=0.5, patience=2)
**ReduceLROnPlateau** abbassa il learning rate in risposta a come va il modello: lo moltiplica per factor solo quando la val_loss smette di migliorare per il numero indicato in patience di epoca, altrimenti lo lascia com’è

| SEED | val_acc | epoca val_acc | val_loss | epoca val_loss |
| ---- | ------- | ------------- | -------- | -------------- |
| 42   | 70.8%   | 9            | 0.931    | 10             |
| 43   | 71.2%   | 10            | 0.928    | 8             |
| 44   | 70.9%   | 10            | 0.924    | 9             |
| 45   | 71.2%   | 9            | 0.919    | 9             |
| 46   | 70.3%   | 9            | 0.937    | 10             |

|        | val_acc    | val_loss |
| ------ | ---------- | -------- |
| Media  | 70,87%     | 0.9276   |
| StdDev | 0.38 punti | 0.0069   |

**Confronto**

|          | Differenza | Margine di errore | Rapporto | Verdetto |
| -------- | ---------- | ----------------- | -------- | -------- |
| val_acc  | −0,01      | 0,24              | 0,0      | rumore |
| val_loss | −0,0004    | 0,0043            | 0,1      | rumore |

_Osservazione_
Qui vale lo stesso ragionamento di prima riguardo alla loss function

Riprovo lo stesso però con 20 epoche

| SEED | val_acc | epoca val_acc | val_loss | epoca val_loss |
| ---- | ------- | ------------- | -------- | -------------- |
| 42   | 72.1%   | 17            | 0.923    | 12             |
| 43   | 71.8%   | 19            | 0.927    | 13             |
| 44   | 71.9%   | 16            | 0.906    | 11             |
| 45   | 71.8%   | 13            | 0.915    | 15             |
| 46   | 71.4%   | 14            | 0.926    | 11             |

|        | val_acc    | val_loss |
| ------ | ---------- | -------- |
| Media  | 71,80%     | 0.9193   |
| StdDev | 0.26 punti | 0.0087   |

**Confronto**

|          | Differenza | Margine di errore | Rapporto | Verdetto |
| -------- | ---------- | ----------------- | -------- | -------- |
| val_acc  | +0,92      | 0,20              | 4,5      | guadagno |
| val_loss | −0,0087    | 0,0049            | 1,8      | rumore |

#### Esperimento 6: ReduceLROnPlateau(factor=0.8, patience=2)
Visto l'evidente necessità di un numero maggiore di epoche rispetto al baseline per ottenere i miglioramenti, in questo test ho settato le epoche a 20

| SEED | val_acc | epoca val_acc | val_loss | epoca val_loss |
| ---- | ------- | ------------- | -------- | -------------- |
| 42   | 71.7%   | 17            | 0.923    | 12             |
| 43   | 71.6%   | 16            | 0.928    | 8             |
| 44   | 72.0%   | 16            | 0.906    | 11             |
| 45   | 71.9%   | 16            | 0.919    | 9             |
| 46   | 71.4%   | 14            | 0.926    | 11             |

|        | val_acc    | val_loss |
| ------ | ---------- | -------- |
| Media  | 71,72%     | 0.9203   |
| StdDev | 0.24 punti | 0.0086   |

**Confronto**

|          | Differenza | Margine di errore | Rapporto | Verdetto |
| -------- | ---------- | ----------------- | -------- | -------- |
| val_acc  | +0,84      | 0,20              | 4,3      | guadagno |
| val_loss | −0,0077    | 0,0049            | 1,6      | rumore |

#### Esperimento 7: ReduceLROnPlateau(factor=0.8, patience=1)
epoche 20

| SEED | val_acc | epoca val_acc | val_loss | epoca val_loss |
| ---- | ------- | ------------- | -------- | -------------- |
| 42   | 72.0%   | 17            | 0.923    | 12             |
| 43   | 71.7%   | 20            | 0.925    | 11             |
| 44   | 71.9%   | 16            | 0.906    | 11             |
| 45   | 72.0%   | 16            | 0.918    | 12             |
| 46   | 71.3%   | 14            | 0.924    | 14             |

|        | val_acc    | val_loss |
| ------ | ---------- | -------- |
| Media  | 71,78%     | 0.9192   |
| StdDev | 0.27 punti | 0.0077   |

**Confronto**

|          | Differenza | Margine di errore | Rapporto | Verdetto |
| -------- | ---------- | ----------------- | -------- | -------- |
| val_acc  | +0,90      | 0,20              | 4,4      | guadagno |
| val_loss | −0,0088    | 0,0046            | 1,9      | rumore |

#### Esperimento 8: ReduceLROnPlateau(factor=0.6, patience=1)
epoche 20

| SEED | val_acc | epoca val_acc | val_loss | epoca val_loss |
| ---- | ------- | ------------- | -------- | -------------- |
| 42   | 72.1%   | 17            | 0.923    | 12             |
| 43   | 71.9%   | 19            | 0.922    | 11             |
| 44   | 71.8%   | 16            | 0.906    | 11             |
| 45   | 71.9%   | 17            | 0.914    | 16             |
| 46   | 71.3%   | 20            | 0.926    | 11             |

|        | val_acc    | val_loss |
| ------ | ---------- | -------- |
| Media  | 71,81%     | 0.9181   |
| StdDev | 0.29 punti | 0.0080   |

**Confronto**

|          | Differenza | Margine di errore | Rapporto | Verdetto |
| -------- | ---------- | ----------------- | -------- | -------- |
| val_acc  | +0,93      | 0,21              | 4,4      | guadagno |
| val_loss | −0,0099    | 0,0047            | 2,1      | guadagno |

#### Esperimento 9: ReduceLROnPlateau(factor=0.25, patience=4)
epoche 20

| SEED | val_acc | epoca val_acc | val_loss | epoca val_loss |
| ---- | ------- | ------------- | -------- | -------------- |
| 42   | 71.9%   | 18            | 0.923    | 12             |
| 43   | 71.8%   | 15            | 0.927    | 14             |
| 44   | 71.8%   | 18            | 0.906    | 11             |
| 45   | 72.0%   | 20            | 0.915    | 16             |
| 46   | 71.4%   | 14            | 0.926    | 11             |

|        | val_acc    | val_loss |
| ------ | ---------- | -------- |
| Media  | 71,78%     | 0.9193   |
| StdDev | 0.23 punti | 0.0085   |

**Confronto**

|          | Differenza | Margine di errore | Rapporto | Verdetto |
| -------- | ---------- | ----------------- | -------- | -------- |
| val_acc  | +0,90      | 0,19              | 4,6      | guadagno |
| val_loss | −0,0087    | 0,0049            | 1,8      | rumore |
#### Riassunto
|Modifica|val_acc|Rapporto acc|Esito|
|---|---|---|---|
|lr 0.002|71,44%|2,8|guadagno|
|lr 0.003|70,85%|−0,1|rumore|
|30 epoche|71,62%|3,9|guadagno|
|Cosine, 10 epoche|70,08%|−4,3|**peggiora**|
|Cosine, 20 epoche|71,58%|3,7|guadagno (anche sulla loss: 0,914, rapporto 3,9)|
|Plateau 0.5/2, 10 epoche|70,87%|0,0|rumore|
|Plateau 0.5/2, 20 epoche|71,80%|4,5|guadagno|
|Plateau 0.8/2, 20 epoche|71,72%|4,3|guadagno|
|Plateau 0.8/1, 20 epoche|71,78%|4,4|guadagno|
|Plateau 0.6/1, 20 epoche|71,81%|4,4|guadagno (loss: rapporto 2,1)|
|Plateau 0.25/4, 20 epoche|71,78%|4,6|guadagno|

Le modifiche che hanno superato il test sono tre: learning rate 0.002, più epoche e uno scheduler. 

Porto le epoche a 20, perché con 30 il risultato migliore arriva sempre tra l'epoca 14 e la 18 e le epoche in più non servono. Come scheduler scelgo ReduceLROnPlateau(factor=0.6, patience=1): le varianti di Plateau sono equivalenti entro il rumore, ma questa ha la val_acc media più alta ed è l'unica che migliora in modo significativo anche la val_loss. Invece di provare tutte le combinazioni, provo direttamente quella con tutte e tre le modifiche.

#### Combinazione 1
**Riferimento:** baseline (lr 0.001, 10 epoche), val_acc 70,88% ± 0,37, val_loss 0,928 ± 0,0068
**Modifica:** lr 0.002 + 20 epoche + ReduceLROnPlateau(factor=0.6, patience=1)

| SEED | val_acc | epoca val_acc | val_loss | epoca val_loss |
| ---- | ------- | ------------- | -------- | -------------- |
| 42   | 72.0%   | 12            | 0.929    | 7              |
| 43   | 71.8%   | 8             | 0.911    | 8              |
| 44   | 71.7%   | 10            | 0.924    | 5              |
| 45   | 72.0%   | 8             | 0.912    | 8              |
| 46   | 71.5%   | 16            | 0.927    | 6              |

|        | val_acc    | val_loss |
| ------ | ---------- | -------- |
| Media  | 71,79%     | 0.9207   |
| StdDev | 0.21 punti | 0.0084   |

**Confronto con il baseline**

|          | Differenza | Margine di errore | Rapporto | Verdetto |
| -------- | ---------- | ----------------- | -------- | -------- |
| val_acc  | +0,91      | 0,19              | 4,8      | guadagno |
| val_loss | −0,0073    | 0,0048            | 1,5      | rumore   |

**Confronto con la modifica singola migliore** (Plateau 0.6/1, 20 epoche, val_acc 71,81% ± 0,29, val_loss 0,918 ± 0,0080)

|          | Differenza | Margine di errore | Rapporto | Verdetto |
| -------- | ---------- | ----------------- | -------- | -------- |
| val_acc  | −0,02      | 0,16              | −0,1     | rumore   |
| val_loss | +0,0026    | 0,0052            | −0,5     | rumore   |

**Esito:** la combinazione è migliore del baseline, ma non migliora la modifica singola migliore. Con lr 0.002 il modello arriva prima al suo massimo (epoche 8–12 invece di 14–20), però il risultato finale è lo stesso. 

#### Combinazione alternativa: CosineAnnealingLR + 15 epoche + lr 0.002
Provo anche una combinazione con CosineAnnealingLR, lo scheduler che da solo ha dato la val_loss migliore. Con lr 0.002 il modello arriva prima al suo massimo, quindi riduco le epoche a 15.

**Riferimento:** baseline (lr 0.001, 10 epoche), val_acc 70,88% ± 0,37, val_loss 0,928 ± 0,0068
**Modifica:** lr 0.002 + 15 epoche + CosineAnnealingLR

| SEED | val_acc | epoca val_acc | val_loss | epoca val_loss |
| ---- | ------- | ------------- | -------- | -------------- |
| 42   | 71.8%   | 12            | 0.911    | 9              |
| 43   | 72.1%   | 12            | 0.906    | 8              |
| 44   | 71.9%   | 9             | 0.915    | 6              |
| 45   | 72.0%   | 13            | 0.906    | 8              |
| 46   | 71.7%   | 13            | 0.910    | 12             |

|        | val_acc    | val_loss |
| ------ | ---------- | -------- |
| Media  | 71,88%     | 0.9096   |
| StdDev | 0.14 punti | 0.0036   |

**Confronto con il baseline**

|          | Differenza | Margine di errore | Rapporto | Verdetto |
| -------- | ---------- | ----------------- | -------- | -------- |
| val_acc  | +1,00      | 0,18              | 5,6      | guadagno |
| val_loss | −0,0184    | 0,0034            | 5,3      | guadagno |

**Confronto con la modifica singola migliore** (Plateau 0.6/1, 20 epoche, val_acc 71,81% ± 0,29, val_loss 0,918 ± 0,0080)

|          | Differenza | Margine di errore | Rapporto | Verdetto |
| -------- | ---------- | ----------------- | -------- | -------- |
| val_acc  | +0,07      | 0,14              | 0,5      | rumore   |
| val_loss | −0,0085    | 0,0039            | 2,2      | guadagno |

**Confronto con CosineAnnealingLR da solo** (20 epoche, lr 0.001, val_acc 71,58% ± 0,22, val_loss 0,914 ± 0,0045)

|          | Differenza | Margine di errore | Rapporto | Verdetto |
| -------- | ---------- | ----------------- | -------- | -------- |
| val_acc  | +0,30      | 0,12              | 2,6      | guadagno |
| val_loss | −0,0042    | 0,0026            | 1,6      | rumore   |

**Confronto con 30 epoche senza scheduler** (esperimento 3: l'epoca migliore è sempre entro la 18, quindi equivale a 20 epoche senza scheduler; val_acc 71,62% ± 0,21, val_loss 0,920 ± 0,0086)

|          | Differenza | Margine di errore | Rapporto | Verdetto |
| -------- | ---------- | ----------------- | -------- | -------- |
| val_acc  | +0,26      | 0,11              | 2,3      | guadagno |
| val_loss | −0,0107    | 0,0042            | 2,6      | guadagno |

**Esito:** sulla val_acc la combinazione è pari a Plateau 0.6/1, ma rispetto alle 30 epoche senza scheduler nessuno scheduler da solo dà un guadagno significativo (rapporti tra −0,3 e 1,5). Questa combinazione è l'unica che le supera su entrambe le metriche, quindi diventa il riferimento della Fase 2.

### Fase 2: Architettura
In questa fase cambio la struttura della rete e tengo fisso il training scelto nella Fase 1: Adam lr 0.002, CosineAnnealingLR, 15 epoche, batch 128.
**Riferimento:** 1 strato nascosto da 128 neuroni con ReLU: 71,88% ± 0,14 su CPU, 71,86% ± 0,17 su GPU.

Ho lavorato in tre passi:
1. **Esperimenti singoli (1–18):** una rete alla volta, per capire cosa conta tra larghezza, profondità e attivazione.
2. **Sweep struttura × attivazione:** 224 esperimenti su GPU, per separare l'effetto della forma, della dimensione e della funzione di attivazione.
3. **Ripetizione a 20 seed:** per scegliere tra le reti migliori, che con 5 seed erano alla pari.

Per ogni rete controllo il numero di parametri, che deve restare sotto 2.600.000. Il dropout lo lascio alla Fase 3, insieme alla regolarizzazione.

Da questa fase la val_loss è quella dell'epoca con la val_acc migliore, cioè del modello che tengo, e non più la minima su tutte le epoche.

#### Assunzioni e regole da ricordare
**Confronti**
- **Rapporto > 2 = differenza reale.** Con 5 seed contro 5 corrisponde a p ≈ 0,08, quindi è una soglia un po' larga. Con 20 contro 20 corrisponde a p ≈ 0,05.
- **5 seed per scartare, 20 per scegliere.** Con 5 seed le reti migliori sembravano tutte alla pari; per scegliere tra reti vicine servono 20 seed (Parte 3).
- **Le medie su 5 seed delle reti scelte sono ottimiste**, di circa 0,1 punti. Se scelgo una rete perché è in alto, una parte del vantaggio è fortuna e con altri seed sparisce (regressione verso la media).
- **Non scelgo mai una rete per il suo seed migliore.** Le due reti con il seed massimo più alto (76,08 e 76,18) sono risultate peggiori in media.
- **Con 5 seed non confronto le deviazioni standard.** Possono sbagliare anche di un fattore 4: la SiLU su 1424-720-352 è passata da 0,07 a 0,30.
- **Con tanti confronti alcune differenze "reali" sono falsi positivi.** I casi al limite (rapporto tra 2 e 2,3) li tratto come dubbi.

**Misure**
- Decido sulla val_acc, perché è la metrica della classifica; la val_loss è un controllo.
- Val_loss alta con val_acc alta vuol dire **sovraconfidenza**: la rete sbaglia con più sicurezza, ma non è peggiore per la classifica.

**Dispositivi e riproducibilità**
- **CPU e GPU non stanno nella stessa tabella.** A parità di seed danno numeri diversi (con ReLU quasi mai identici), anche se le medie coincidono. Confronto solo run fatte sullo stesso dispositivo.
- **Su Colab CPU uso solo Intel Xeon @ 2.20GHz:** l'AMD EPYC non riproduce il riferimento. Su GPU uso solo la T4.
- **A ogni runtime nuovo rilancio prima il riferimento** e controllo che riproduca i valori per seed.
- **Il seed decide l'inizializzazione e l'ordine dei batch; lo split resta fisso** (SPLIT_SEED 42). Lo stesso seed dà lo stesso ordine dei batch a tutte le reti, quindi c'è un debole effetto comune del seed.

**Vincoli della consegna**
- Solo `nn.Sequential` con `nn.Linear`, attivazioni standard con le opzioni di default e `Dropout`. Niente BatchNorm o moduli personalizzati.
- **Al massimo 2.600.000 parametri e 10 MiB.** Parametri = somma di (ingressi × uscite + uscite) per ogni `nn.Linear`. La rete a uno strato più larga ammessa ha 3264 neuroni.

**Training**
- **Il training resta quello della Fase 1.** Tutti i risultati di questa fase valgono per questa configurazione: un'attivazione come ELU potrebbe aver bisogno di più epoche.
- **Con Cosine, T_max = numero di epoche.** Più epoche senza regolarizzazione non servono: le reti grandi chiudono con train_loss ≈ 0.
- **ReduceLROnPlateau deve controllare la val_acc** (`mode="max"`), non la val_loss. La val_loss risale già dall'epoca 3–4 e il Plateau abbasserebbe il learning rate troppo presto.

**Sweep e registro**
- **A parità di budget confronto la forma; a parità di forma confronto la dimensione.** I budget hanno uno scarto ≤ 4%.
- **Ogni seed va nel registro** (foglio «Registro esperimenti sketch»), con id `F2-<strati>-<attivazione>`.
- **Nelle liste di strutture del codice niente `"""` per commentare.** Le `"""` creano stringhe e una struttura può sparire in silenzio: uso `#`.

#### Le funzioni di attivazione
Tutte le attivazioni si usano con le opzioni di default, come richiede la consegna.

- **ReLU** (`nn.ReLU()`, riferimento): restituisce x se è positivo, altrimenti 0. È la più semplice e la più veloce. Il difetto è che un neurone che riceve sempre input negativi ha gradiente 0 e smette di imparare (neurone "morto").
- **GELU** (`nn.GELU()`): restituisce x·Φ(x), dove Φ è la funzione di ripartizione della normale standard, quindi pesa l'input per la probabilità che sia positivo. È una versione liscia di ReLU ed è usata nei Transformer. Il vantaggio si vede soprattutto nelle reti profonde; è più costosa da calcolare e su una rete con un solo strato il guadagno può essere nullo.
- **SiLU** (`nn.SiLU()`, detta anche Swish): restituisce x·σ(x), dove σ è la sigmoide. Ha quasi la stessa forma di GELU e di solito dà risultati molto simili, con gli stessi pregi e difetti.
- **LeakyReLU** (`nn.LeakyReLU()`): come ReLU, ma per x negativo restituisce 0,01·x invece di 0. Il gradiente non è mai zero, quindi non ci sono neuroni morti. La pendenza 0,01 è molto piccola, quindi spesso il risultato è quasi identico a quello di ReLU.
- **ELU** (`nn.ELU()`): per x positivo restituisce x, per x negativo eˣ − 1, che scende dolcemente fino a −1. Gli output hanno media più vicina a 0 e questo può accelerare l'apprendimento, soprattutto in una rete senza normalizzazione come questa. È più lenta perché calcola un esponenziale, e per x molto negativi il gradiente torna quasi a 0.
- **Tanh** e **Sigmoid** (`nn.Tanh()`, `nn.Sigmoid()`): le ho provate solo nello sweep, sulle reti da 2,4M, come confronto con le funzioni classiche.

#### Parte 1 — Esperimenti singoli
Ogni esperimento ha 5 seed (42–46). Il rapporto è calcolato contro il riferimento dello stesso dispositivo.

| Esp. | Rete | Attiv. | Disp. | Parametri | val_acc | val_loss | Rapporto acc |
|---|---|---|---|---|---|---|---|
| rif | 128 | ReLU | CPU | 101.770 | 71,88% | 0,915 | — |
| 1 | 128-128 | ReLU | CPU | 118.282 | 71,90% | 0,969 | 0,1 |
| 2 | 128 ×4 | ReLU | CPU | 151.306 | 71,74% | 1,032 | −0,8 |
| 3 | 1024-512-256-128 | ReLU | CPU | 1.494.154 | 73,03% | 1,260 | 6,6 |
| 4 | 1024-512-256-128 | LeakyReLU | CPU | 1.494.154 | 73,70% | 1,806 | 11,6 |
| 5 | 1024-512-256-128 | GELU | CPU | 1.494.154 | 74,46% | 1,869 | 11,5 |
| 6 | 2048-384-128 | ReLU | CPU | 2.445.066 | 73,86% | 1,766 | 15,7 |
| 7 | 2048-384-128 | GELU | CPU | 2.445.066 | 75,23% | 1,743 | 18,7 |
| 8 | 2048-384-128 | ELU | CPU | 2.445.066 | 73,75% | 1,203 | 13,7 |
| 9 | 3200 | ReLU | CPU | 2.544.010 | 74,50% | 1,131 | 17,7 |
| 10 | 3200 | GELU | CPU | 2.544.010 | 74,60% | 1,195 | 24,6 |
| 11 | 768 ×4 | GELU | CPU | 2.382.346 | 74,08% | 1,962 | 15,7 |
| 12 | 2048-384-128-64-32 | GELU | CPU | 2.454.442 | 74,54% | 1,915 | 19,3 |
| 13 | 128 | ELU | CPU | 101.770 | 72,26% | 0,897 | 3,4 |
| 14 | 128 | LeakyReLU | CPU | 101.770 | 72,04% | 0,917 | 1,0 |
| 15 | 128 | GELU | CPU | 101.770 | 72,30% | 0,914 | 3,0 |
| 16 | 128 | SiLU | CPU | 101.770 | 72,35% | 0,912 | 3,7 |
| rif | 128 | ReLU | GPU | 101.770 | 71,86% | 0,917 | — |
| 7 | 2048-384-128 | GELU | GPU | 2.445.066 | 75,29% | 1,688 | 32,9 |
| 17 | 2048 | ReLU | GPU | 1.628.170 | 74,25% | 1,097 | 22,9 |
| 18 | 3200 | SiLU | GPU | 2.544.010 | 74,00% | 1,087 | 15,0 |

![Fase 2 - Esperimenti singoli.png](../img/single_experiments.png)

**Osservazioni**
- **La profondità a larghezza 128 non serve** (esp. 1–2): l'accuracy non cambia e la val_loss peggiora.
- **Conta la larghezza:** con un primo strato largo l'accuracy sale di 2–3,4 punti (esp. 3, 6, 9, 17).
- **La GELU aiuta nelle reti profonde, non in quelle a uno strato.** Su 3–4 strati dà +1,4 punti (esp. 5 contro 3, esp. 7 contro 6). Su 3200 non cambia niente (esp. 10 contro 9, rapporto 0,6). Sulla rete da 128, GELU, SiLU ed ELU danno circa +0,4 punti; LeakyReLU niente.
- **Troppi strati peggiorano:** 768 ×4 (esp. 11) e 2048-384-128-64-32 (esp. 12) perdono 0,7–1,2 punti rispetto all'esp. 7.
- **La val_loss peggiora in tutte le reti grandi,** anche quando l'accuracy sale. È più alta con più strati (1,7–2,0) che con uno strato solo (1,1–1,2).
- **CPU e GPU danno le stesse medie** (riferimento ed esp. 7: rapporti −0,2 e 0,3), ma numeri diversi seed per seed.

La migliore della parte 1 è l'esp. 7 (2048-384-128 GELU, 75,29% su GPU). Però ogni esperimento cambiava più cose insieme (forma, dimensione, funzione), quindi non potevo dire quale contasse davvero. Per questo ho fatto lo sweep.

#### Parte 2 — Sweep struttura × attivazione
**Come l'ho fatto**
- **11 forme × 4 budget** di parametri (0,3M, 0,6M, 1,2M, 2,4M), con scarto ≤ 4% dentro ogni budget. Ogni forma è la stessa rete scalata.
- **Funzioni:** ReLU, GELU, SiLU ed ELU su tutte le 44 reti. LeakyReLU, Tanh e Sigmoid solo sul budget 2,4M.
- **14 reti in più**, solo con GELU, vicine al limite di 2,6M: servono per le domande su profondità e profilo (serie A, B, C).
- 5 seed per rete, GPU T4: 224 esperimenti.

Val_acc media della GELU per forma e budget (le reti nella colonna "Rete a 2,4M"; agli altri budget la forma è la stessa, più piccola):

| Forma | Rete a 2,4M | 0,3M | 0,6M | 1,2M | 2,4M |
|---|---|---|---|---|---|
| imbuto ripido | 2016-384-128 | 73,09 | 73,54 | 74,84 | **75,45** |
| clessidra | 1888-240-1888 | 72,78 | 73,79 | 74,84 | 75,29 |
| costante ×2 | 1200-1200 | **73,28** | **74,18** | 74,64 | 75,20 |
| imbuto dolce | 1424-720-352 | 72,87 | 73,49 | 74,82 | 75,16 |
| imbuto lungo | 1408-704-352-176 | 72,67 | 73,37 | 74,61 | 74,95 |
| singolo | 3024 | 73,12 | 73,68 | 74,23 | 74,56 |
| rombo | 688-1360-688 | 72,96 | 73,67 | 73,93 | 74,40 |
| costante ×4 | 768 ×4 | 72,77 | 73,39 | 73,57 | 74,14 |
| espansione | 448-896-1808 | 72,62 | 72,57 | 73,03 | 73,32 |
| costante ×8 | 528 ×8 | 71,47 | 71,98 | 72,50 | 72,60 |
| ingresso stretto | 352-5760 | 72,19 | 71,80 | 71,90 | 72,56 |

##### Funzioni di attivazione
![Fase 2 - Funzioni per budget.png](../img/activations_by_budget.png)

- **La GELU migliora più delle altre quando crescono i parametri:** +0,55 punti a ogni raddoppio, contro circa +0,4 di ReLU e SiLU e +0,09 dell'ELU. A 2,4M è prima su 7 forme su 11.
- **Sulle reti piccole è meglio la SiLU:** a 0,3M batte la GELU su 10 forme su 11 (t appaiato sulle forme, p = 0,025). Da 1,2M è davanti la GELU.
- **L'ELU si ferma** intorno al 73,2%, ma ha la val_loss più bassa (in media 1,06 contro 1,48 della GELU) e tocca il minimo della val_loss più tardi (epoca 7 invece che 3–4).
- **Nelle reti a 8 strati costanti vince l'ELU.** La ReLU perde circa 2 punti e la Sigmoid non impara proprio (10%, cioè il caso).
- **Sull'ingresso stretto vince la ReLU,** con il vantaggio più netto dello sweep (rapporto 7,4).
- **La Tanh è la peggiore; la LeakyReLU vale quanto la ReLU.**

_Cosa può voler dire:_ la GELU, morbida vicino allo zero, sfrutta meglio la capacità in più. Nelle reti profonde senza normalizzazione conta come passa il segnale: l'ELU tiene le attivazioni centrate, con la ReLU molti neuroni si spengono, e con la Sigmoid il gradiente svanisce (derivata ≤ 0,25, moltiplicata 8 volte). Il vantaggio della SiLU sulle reti piccole per ora è solo un'osservazione: non ho una spiegazione sicura.

##### Dimensione e overfitting
Per ogni rete misuro la **distanza** (val_loss − train_loss all'ultima epoca) e la **risalita** (val_loss finale − val_loss minima).

![Fase 2 - Overfitting a forma fissa.png](../img/overfitting_by_size.png)

- **La val_loss tocca il minimo presto, verso l'epoca 2–4, poi risale molto,** mentre la val_acc sale fino all'epoca 10–15. La curva della val_loss ha una forma a S; l'appiattimento finale viene dal Cosine.
- **Con più parametri la distanza cresce, ma sempre meno.** Nell'imbuto ripido cresce di +0,46, poi +0,11, poi +0,06; nell'imbuto dolce si ferma già dopo 0,6M.
- **L'ingresso stretto è l'unica forma in cui la val_loss minima peggiora con i parametri** (0,892 → 0,926), e ha la distanza più alta (2,05).
- **Le reti a uno strato si allontanano meno di tutte:** distanza 0,9–1,25 contro 1,5–2,0 delle altre.

_Cosa può voler dire:_ dopo l'epoca 3–4 la rete inizia a memorizzare il training set e diventa troppo sicura di sé, ma intanto continua a migliorare il ranking delle classi. Nell'ingresso stretto l'informazione si perde già nel primo strato e lo strato largo dopo serve solo a memorizzare.

##### Profilo delle larghezze
![Fase 2 - Profilo e profondita.png](../img/shape_and_depth.png)

- **Le forme migliori sono imbuto ripido, costante ×2, imbuto dolce e clessidra.** Le peggiori sono espansione, costante ×8 e ingresso stretto.
- **2 e 3 strati si equivalgono; dal 4° in poi ogni strato costa circa 0,4 punti** (serie A, primo strato 2656): da 2 a 3 strati rapporto 0,1, da 3 a 4 rapporto 1,5, poi 2,2 e 3,1, quindi dal 5° strato il calo è reale.
- **Discesa graduale o appiattita è indifferente:** 2656-176-128 e 2784-128-128 sono pari (serie B). Lo stesso vale per l'ultimo strato costante o in discesa (serie C, rapporto 1,2).
- **Uno strato troppo stretto prima delle uscite fa male:** 3168-32 perde 0,5 punti contro 2656-192 (rapporto 2,6).
- **La clessidra va bene solo con budget grandi:** una strozzatura di 144–240 neuroni basta, una di 48 no.

_Cosa può voler dire:_ conta prima di tutto non comprimere subito l'input, poi tenere pochi strati; il profilo preciso conta meno. Un primo strato largo estrae tante feature dai 784 pixel e poi bastano uno o due strati per combinarle.

#### Parte 3 — Ripetizione a 20 seed
Con 5 seed le migliori reti GELU erano tutte alla pari, quindi ho portato 15 reti a 20 seed (seed 42–61, 230 run su T4). Ho scelto: i 6 candidati, SiLU contro GELU sulla stessa rete, le due reti con deviazioni standard diverse, e la rete a uno strato.

| Rete | Attiv. | 5 seed | 20 seed | val_loss | Rapporto vs 2272-336-128 |
|---|---|---|---|---|---|
| 2272-336-128 | GELU | 75,47 ± 0,17 | **75,43 ± 0,26** | 1,72 | — |
| 2272-352 | GELU | 75,44 ± 0,37 | 75,37 ± 0,30 | 1,48 | −0,7 |
| 2656-192 | GELU | 75,36 ± 0,21 | 75,35 ± 0,26 | **1,41** | −1,1 |
| 2016-384-128 | GELU | 75,45 ± 0,43 | 75,32 ± 0,36 | 1,69 | −1,1 |
| 2656-176-128 | GELU | 75,32 ± 0,55 | 75,24 ± 0,31 | 1,66 | −2,2 |
| 2784-128-128 | GELU | 75,34 ± 0,47 | 75,19 ± 0,31 | 1,63 | −2,7 |
| 1424-720-352 | GELU | 75,16 ± 0,49 | 75,20 ± 0,36 | 1,74 | −2,3 |
| 1424-720-352 | SiLU | 75,30 ± 0,07 | 75,08 ± 0,30 | 1,67 | −4,0 |
| 896-448-224 | GELU | 74,82 ± 0,14 | 74,66 ± 0,27 | 1,75 | −9,3 |
| 880-432-224-112 | GELU | 74,61 ± 0,31 | 74,34 ± 0,36 | 1,83 | −11,2 |
| 896-448-224 | SiLU | 74,53 ± 0,39 | 74,54 ± 0,28 | 1,61 | −10,6 |
| 880-432-224-112 | SiLU | 74,36 ± 0,20 | 74,26 ± 0,25 | 1,50 | −14,7 |
| 3024 | GELU | 74,56 ± 0,25 | 74,49 ± 0,26 | 1,17 | −11,6 |
| 3024 | ReLU | 74,44 ± 0,18 | 74,39 ± 0,19 | 1,09 | −14,6 |
| 3264 | ReLU | — | 74,28 ± 0,22 | 1,11 | −15,1 |

![Fase 2 - Venti seed.png](../img/twenty_seeds.png)
Ogni punto è un seed: i cerchi viola sono i seed 42–46, i punti grigi i 15 nuovi. La barra nera è la media su 20 seed con ± 2 errori standard.

**Osservazioni**
- **2272-336-128 resta la migliore, ma è alla pari con 2272-352, 2656-192 e 2016-384-128:** differenze di 0,06–0,11 punti.
- **2656-176-128 e 2784-128-128 sono davvero sotto,** e sono proprio le due con il seed massimo più alto.
- **A parità di accuracy le reti a 2 strati hanno una val_loss molto più bassa:** 1,41–1,48 contro 1,72.
- **La SiLU non è più stabile:** su 1424-720-352 la deviazione standard passa da 0,07 a 0,30. Sulla stessa rete SiLU e GELU sono pari; contro la migliore GELU la SiLU perde (rapporto 4,0).
- **Le deviazioni standard di 896-448-224 e 880-432-224-112 sono uguali** (test F: p 0,24 e 0,65). Le medie invece no: 3 strati battono 4 di circa 0,3 punti, con GELU e con SiLU (rapporto 3,2 e 3,3).
- **Allargare la rete a uno strato fino al limite non serve:** 3264 ReLU non migliora 3024 (rapporto −1,7), e ReLU e GELU sono pari.
- **Quasi tutte le medie scendono passando da 5 a 20 seed** (13 reti su 15): i 15 seed nuovi sono in media 0,12 punti sotto i primi 5.

_Cosa può voler dire:_ il terzo strato aggiunge sovraconfidenza senza aggiungere accuracy. Il calo delle medie ha due cause. La prima è la selezione: avevo scelto queste reti perché erano in alto con i seed 42–46. La seconda è che i seed 42–46 sono stati un po' favorevoli per tutte le reti (analisi della varianza sui 20 seed: p 0,0001, ma con correlazione media tra reti di solo 0,1).

#### Conclusioni della Fase 2
1. **Nuovo riferimento per la Fase 3: 2272-336-128 con GELU** (2.591.674 parametri). Ha 75,43% ± 0,26 su 20 seed, +3,6 punti sul riferimento della fase (rapporto circa 37).
2. **Porto avanti anche 2656-192 con GELU:** stessa accuracy, val_loss più bassa (1,41 contro 1,72) e solo 2 strati. La regolarizzazione agisce proprio sulla sovraconfidenza, quindi potrebbe cambiare l'ordine tra le due.
3. **Regole per l'architettura:** primo strato molto largo (2000–2700 neuroni), poi 1 o 2 strati in discesa ripida, nessuno strato sotto circa 128 neuroni, GELU.
4. **Il problema da risolvere non è l'accuracy ma la sovraconfidenza:** nelle reti a più strati la val_loss quasi raddoppia dopo l'epoca 3–4. È il punto di partenza della Fase 3 (AdamW, Dropout).

**Limiti**
- **Training fisso:** ho tenuto quello della Fase 1 per tutte le reti, ma alcune funzioni o reti potrebbero volere un training diverso.
- **Solo validation:** con tanti confronti la rete migliore ha una stima un po' ottimista. Il test set lo uso solo alla fine.
- **Config «salto» non ancora confrontata:** una configurazione esterna (784-1024-1024-512-10 GELU, AdamW, OneCycle, 50 epoche) arriva a 76,21%. Cambia però più cose insieme, quindi la valuto nella Fase 3.
- **Non provati:** discesa lineare contro dimezzamento. Da controllare ancora i "gradini" nella risalita della val_loss dell'imbuto dolce.

### Fase 3: Regolarizzazione
In questa fase provo le modifiche che limitano l'overfitting. Tengo fisso il training della Fase 1 e l'architettura scelta nella Fase 2.
**Riferimento:** 2272-336-128 con GELU, Adam lr 0.002, CosineAnnealingLR, 15 epoche, batch 128: 75,43% ± 0,26 su 20 seed (GPU).
Provo le stesse modifiche anche su 2656-192 con GELU (75,35% ± 0,26). Ha la stessa accuracy ma una val_loss più bassa, quindi la regolarizzazione potrebbe cambiare l'ordine tra le due.

Il problema da risolvere è la sovraconfidenza: nella Fase 2 la val_loss tocca il minimo all'epoca 3–4 e poi quasi raddoppia, mentre la train_loss arriva a circa 0.

- **Weight decay (AdamW):** 0,001, 0,01, 0,05 e 0,1. Uso AdamW perché in PyTorch il weight_decay di Adam è una penalità L2 nel gradiente, non il decadimento disaccoppiato. Con lr 0,002, valori più piccoli di 0,001 in 15 epoche non si vedrebbero.
- **Dropout:** 0,1, 0,2, 0,3 e 0,5, dopo ogni attivazione (Linear → GELU → Dropout).
- **Label smoothing:** 0,05 e 0,1. Agisce direttamente sulla sovraconfidenza. Train_loss e val_loss le misuro comunque con la cross-entropy semplice, così restano confrontabili con le fasi precedenti.

Provo ogni modifica da sola, con 5 seed (42–46), e la confronto con il riferimento sugli stessi seed: i seed 42–46 sono stati un po' favorevoli.

Alla fine della fase provo le combinazioni delle modifiche vincenti, anche con 30 epoche: con la regolarizzazione la train_loss non arriva più a zero e più epoche possono servire. I finalisti li porto a 20 seed.

Come confronto esterno rilancio su GPU la configurazione «salto», che su CPU arrivava a 76,21%: 784-1024-1024-512-10 GELU, dropout 0,4/0,4/0,3, AdamW wd 0,05, OneCycle, label smoothing 0,1, 50 epoche.

**Epoche (`EPOCHS`)**  
Un’epoca è un passaggio completo su tutti i disegni del training set. Con più epoche la rete studia più a lungo. Le nostre reti però, già a 15 epoche, sanno il training set a memoria: più epoche da sole non servono. Possono servire insieme alle altre tre variabili, perché queste rendono lo studio più difficile.

**Weight decay (`WEIGHT_DECAY`)**  
A ogni passo rimpicciolisce un po’ tutti i pesi della rete, verso zero. I pesi grandi danno decisioni nette ed estreme; i pesi piccoli danno decisioni più morbide. Così la rete non si fissa sui dettagli dei disegni di training. Se il valore è troppo alto, i pesi restano troppo piccoli e la rete impara poco.

**Dropout (`DROPOUT`)**  
Durante il training spegne a caso una parte dei neuroni, diversa a ogni passo. Con 0,3 ne spegne il 30%. È come una squadra in cui ogni giorno manca qualcuno: tutti devono saper fare il lavoro, nessuno può contare su un solo collega. La rete impara cose più robuste. In validation i neuroni sono tutti accesi. Con un valore troppo alto (0,5) la rete fa fatica a imparare.

**Label smoothing (`LABEL_SMOOTHING`)**  
Normalmente la risposta giusta è «100% questa classe, 0% le altre». Con 0,1 diventa circa «90% questa classe e il 10% diviso tra le altre». La rete impara che non deve mai essere sicura al 100%. È la variabile che colpisce più direttamente la sovraconfidenza. Aiuta anche con i disegni ambigui, che potrebbero essere due cose diverse. Con un valore troppo alto le risposte diventano troppo incerte
