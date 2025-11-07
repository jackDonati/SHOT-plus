Ok ora sempre nella cartella uda2/ aggiungi un altro script main image_target_continual.py. Non toccare gli altri file già presenti, però se lo reputi necessario splitta le funzioni chiamate da image_target_continual.py in più sottomoduli. In questo nuovo main dovrai replicare la stessa cosa che viene fatta in image target.py, però in ottica continual learning con i dati che arrivano in sequenza (di continual batch in continual batch). 

In particolare, gli argomenti in ingresso dovranno essere gli stessi, con la differenza che --t dovrà essere una lista di interi che indica una sequenza di domini (anche potenzialmente uno solo), anzi che un unico intero com'è adesso, dal momento che il modello verrà adattato in modalità continual sulla sequenza di domini target indicata da --t senza che venga reinizializzato allo stato del modello source tra un dominio target e l'altro. Ci dovranno essere altri parametri: 

--train_split: un intero che applica all'intero dominio uno split random (ripetibile tramite --seed) training-test e adatta solo su training (per poi testare su test alla fine dello streaming della partizione training). Ex: se train_split == 70 allora 70% train e 30% test. Se train_split non è un intero (ex: None), allora non fare nessuno split, training e poi test alla fine su tutto il dominio. Importante: alla fine dello stream di ogni dominio testa (eventualmente solo sulla partizione test quando --train_split indica ciò) su tutti i domini target, sia presenti che futuri, della sequenza, e conserva le accuratezze (calcolate come da cal_acc) in una matrice A TxT, dove T è il numero di domini target (le righe indicano i domini su cui viene misurata l'accuratezza, le colonne gli istanti di tempo corrispondenti alle transizioni tra domini alle quali vengono misurate le accuratezze)

--continual_batch_size: è il numero di nuovi campioni random (tutte le cose random che ti chiedo di fare devono essere ripetibili con --seed) del target domain corrente (o dalla sua partizione di training se indicato da --train_split) che arriva volta per volta. Lo stesso dato non può appartenere a più continual batch, quando tutti i dati sono arrivati una volta termina lo stream del dominio (in analogia alla suddivisione di un'epoca in mini-batch).

--class_buffer_size: una parte dei dati dei continual batch vengono trattenuti all'interno di un replay buffer. --class_buffer_size indica quanti slot ci sono all'interno del replay buffer per singola classe per dominio target (ex: 10 classi e 3 domini significa che il replay buffer dovrà avere 10*3*class_buffer_size slot totali, suddivisi in 3*10 sotto-buffer). Le transizioni di dominio target si suppongono note, mentre la classe dei samples viene stabilita sulla base dello pseudo label (quelli assegnati dal metodo obtain_label), in questo modo ogni nuovo dato selezionato può essere inserito nel corretto sotto-buffer. Importante: stiamo facendo continual UDA, quindi i label non devono MAI ESSERE UTILIZZATI DALL'ALGORITMO, se non per misurare le accuratezze.

--replay: numero di samples random selezionati all'interno del replay buffer ad ogni nuovo continual batch, vengono uniti a quest'ultimo per fare adattamento. Se nel replay buffer ci sono meno di --replay elementi allora usalo tutto. Se replay == None anche questa volta usa tutto il replay buffer.

Il protocollo è il seguente: 

Nomenclatura: per pseudolabel intendo i label ottenuti da clustering con obtain_label, per soft label quelli assegnati dal classificatore finale con softmax on top.

Il replay buffer parte vuoto. 
Ad un istante t, arriva un continual batch Xt, questo viene unito a --replay elementi selezionati random dal replay buffer B{t-1}. Utilizzando questo nuovo set Ut, ottenuto dall'unione di Xt e --replay vecchi elementi del replay buffer (che chiamiamo R), faccio clustering e assegno gli pseudo label come in obtain_label, poi addestro il modello su Ut come in image_target.py (stesse loss, stessa tecnica). In questo caso i parametri esistenti --max_epoch e --batch_size indicano quante epoche addestro su Ut ad ogni iterazione t (i.e., ad ogni nuovo continual batch) e quanto sono grandi i mini batch che uso durante questo addestramento. Una volta aggiornato il modello, ricalcolo i soft label (Yt, Zt) di Xt, dove Yt sono i soft label e Zt sono i classification score (da softmax finale) e ricalcolo anche i soft label per B{t-1} ottenendo V{t-1}. 
Qui definisci un metodo buffer manager che prende in ingresso (Xt,Yt,Zt,B{t-1},V{t-1}) in aggiunta ad un buffer con gli pseudolabel più recenti per Xt e B{t-1} (per Xt e il sottoinsieme R di B{t-1} sono quelli assegnati all'stante corrente t prima dell'aggiornamento dei pesi, per i restanti elementi di B{t-1} sono quelli più recenti ottenuti alle itarazioni precedenti a t). Il metodo buffer manager deve essere il più possibile incapsulato, ovvero devo essere in grado di cambiare la politica di rimpiazzo senza modificare altri punti del codice. La politica di rimpiazzo che voglio che implementi è descritta in context.md nella directory principale (la notazione dei pedici lì è legggermente diversa, t indica il dominio target e j l'istante temporale, e quando si parla di classe c, dal momento che non è nota, si parla di quella assegnata da pseudolabel e che deve essere coerente con il soft label).

Per quello che riguarda i log, nella cartella san/uda/office (o nelle altre cartelle di output che vengono generate quando inserirsco degli argomenti diversi per --output, --da e --dset), devi generare una cartella nominata come la sequenza delle prime lettere dei domini della sequenza indicata, prima quella del source poi quelli indicati da --t (in analogia a AD e AW). Qui voglio che salvi il modello al termine dell'adattamento su ogni target domain della sequenza in file .pt (con nomi diversi per risalire a quale dominio corrisponde il file), in più un file di log come quello che vedi adesso con tutti i parametri di ingresso e le accuratezze. 

I log delle accuratezze devono essere principalmente quelli della matrice A TxT (un'accuratezza per ogni dominio target misurata alla fine di ogni adattamento su un dominio, eventualmente sulla partizione di test se indicato da --train_split), più altri analoghi a quelli che vengono fatti nella versione attuale: scompare però l'argomento --interval e si aggiunge un nuovo argomento --interval_batch, che indica ogni quanti continual batch (non mini-batch!) facciamo un test intermedio su tutto il target domain corrente (o la sua partizione di test) e stampiamo il log.

Voglio anche una progress bar che indica a che target domain siamo, a che continual batch (Xt) siamo ed anche epoche e mini batch per il singolo addestramento su Ut.


# Che cosa fa il Buffer Manager (passi chiave)

Dopo aver finito l’update sul batch 𝑋𝑡𝑗, il manager riceve:

le predizioni softmax e le pseudolabel (da clustering) sia per il batch corrente 
𝑋𝑡𝑗 sia per il buffer precedente 𝐵𝑡𝑗−1 (calcolano soft‑labels anche per i campioni in buffer con lo stato corrente del modello),
e costruisce il nuovo stato di buffer 𝐵𝑡𝑗


Passo 1 — Filtro per “label‑agreement”.
Scarta sia nel continual batch sia nel buffer precedente i campioni in cui argmax softmax (soft label) e pseudolabel di cluster non coincidono. Restano solo campioni “consistenti”. 

Passo 2 — Ordinamento per confidenza (solo sul batch in arrivo).
I campioni del batch rimanenti sono raggruppati per classe 
𝑌𝑡𝑗
e ordinati per confidenza (score softmax). (Sez. III‑B)

Passo 3 — Riempimento per classe con vincolo di capienza.
Il buffer è bilanciato per classe: ogni classe ha un numero fisso di “slot”.
Per ogni classe 𝑐:

Se i campioni del batch per la classe 𝑐 sono più degli slot:
si tengono i più confidenti fino a saturare gli slot della classe. Questo è il punto in cui la confidenza governa la selezione quando c’è sovra‑domanda.

Se i campioni del batch per la classe 
𝑐 sono meno degli slot:
dopo aver preso tutti quelli del batch (filtrati), gli slot rimasti si riempiono “randomly” pescando tra i campioni della stessa classe già presenti nel buffer precedente 𝐵𝑡𝑗−1 (ovviamente dopo il filtro di label‑agreement).


# Pseudocodice fedele alla descrizione

Per ogni classe 𝑐 (slot per classe = 𝑆):

C_batch = {x ∈ X_t^j : label-agreement e pred_classe=c}
ordina C_batch per confidenza softmax ↓
take = primi min(S, |C_batch|)  # confidenza se overflow

if |take| < S:
    C_prev = {x ∈ B_t^{j-1} : label-agreement e classe=c}
    fill = campioni scelti a caso da C_prev fino a raggiungere S  # top-up random
    take = take ∪ fill

B_t^j[c] = take


########################

