import tf from '@tensorflow/tfjs';

async function trainModel(inputXs, outPutYs){
    const model = tf.sequential();

    model.add(tf.layers.dense({inputShape:[7], units: 80, activation: 'relu'}))
    //tf.layers.dense cria uma camada densa e conectada que recebe 7 entradas 
    //temos 80 neurônios na camada, units, quanto mais neuronios mais complexidade e mais processamento ela usa
    // O relu ele funciona como um filtro, o que for bom ele deixa passar, o que for ruim ele bloqueia
    //Positivos passam, negativos ou zero é bloqueado

    // A saída será 3 neuronios um pra cada categoria, premium, medium e basic
    model.add(tf.layers.dense({units: 3, activation:'softmax'}))
    //o softmax normaliza a saída em probabilidades, ou seja, a soma das 3 saídas será 1, 
    // e cada saída será a probabilidade de ser premium, medium ou basic
     
    //precisamos compilar o modelo:
    model.compile({
        optimizer:'adam', loss:'categoricalCrossentropy', metrics:['accuracy']
    })
    // O adam é um treinador pessoal para redes neurais
    //ajusta os pesos de forma eficiente e inteligente

    //Já o loss é a função de perda, que mede o quão ruim o modelo está se saindo,
    //categoricalCrossentropy é uma função de perda usada para problemas de classificação multiclasse, 
    //como o nosso caso, onde temos 3 categorias (premium, medium e basic)

    //Treinamento do Modelo

    //verbose desabilita os logs
    //epochs quantidade de vezes que vai passar nos dados
    //shuffle embaralha os dados a cada época, para evitar que o modelo memorize a ordem dos dados
    await model.fit(inputXs, outPutYs,
        {   
            verbose:0,
            epochs:100,
            shuffle:true,
            callbacks:{
                onEpochEnd: (epoch, log) => console.log(`Epoch: ${epoch} - loss = ${log.loss}`)
            }
        })
        return model;
}

async function predict(model, pessoa){
    //transformar o array js para tensor
    const tfInput = tf.tensor2d(pessoa)

    const pred = model.predict(tfInput)//faz a predição com o modelo treinado
    const predArray = await pred.array() //transforma o tensor de volta para array js
      return predArray[0].map((prob, index) => ({prob,index}))
}

// Exemplo de pessoas para treino (cada pessoa com idade, cor e localização)
// const pessoas = [
//     { nome: "Erick", idade: 30, cor: "azul", localizacao: "São Paulo" },
//     { nome: "Ana", idade: 25, cor: "vermelho", localizacao: "Rio" },
//     { nome: "Carlos", idade: 40, cor: "verde", localizacao: "Curitiba" }
// ];

// Vetores de entrada com valores já normalizados e one-hot encoded
// Ordem: [idade_normalizada, azul, vermelho, verde, São Paulo, Rio, Curitiba]
// const tensorPessoas = [
//     [0.33, 1, 0, 0, 1, 0, 0], // Erick
//     [0, 0, 1, 0, 0, 1, 0],    // Ana
//     [1, 0, 0, 1, 0, 0, 1]     // Carlos
// ]

// Usamos apenas os dados numéricos, como a rede neural só entende números.
// tensorPessoasNormalizado corresponde ao dataset de entrada do modelo.
const tensorPessoasNormalizado = [
    [0.33, 1, 0, 0, 1, 0, 0], // Erick
    [0, 0, 1, 0, 0, 1, 0],    // Ana
    [1, 0, 0, 1, 0, 0, 1]     // Carlos
]

// Labels das categorias a serem previstas (one-hot encoded)
// [premium, medium, basic]
const labelsNomes = ["premium", "medium", "basic"]; // Ordem dos labels
const tensorLabels = [
    [1, 0, 0], // premium - Erick
    [0, 1, 0], // medium - Ana
    [0, 0, 1]  // basic - Carlos
];

// Criamos tensores de entrada (xs) e saída (ys) para treinar o modelo
const inputXs = tf.tensor2d(tensorPessoasNormalizado)
const outputYs = tf.tensor2d(tensorLabels)

inputXs.print();
outputYs.print();

const model = await trainModel(inputXs, outputYs); // Treinamos o modelo com os dados de entrada e saída

const pessoa = {nome: 'João', idade: 28, cor: 'verde', localizacao: 'Curitiba'}
//Normalizando a idade da nova pessoa usando o mesmo padrão do treino
// Exemplo: idade 28 anos, idade_min = 25, idade_max = 40, então (28 - 25) / (40 - 25) = 0.2

const pessoaTensorNormalizado = [
    [
0.2, // Idade normalizada (28 anos)
0,  // Cor Azul
0,  // Cor Vermelho
1,  // Cor Verde
0, // Localização São Paulo
0, // Localização Rio
1 // Localização Curitiba
    ]
]

//Tem que ser um array de arrays

const predictions = await predict(model, pessoaTensorNormalizado) // Fazemos a previsão para a nova pessoa
const results = predictions.sort((a, b) => b.prob - a.prob)
                           .map(p => `${labelsNomes[p.index]} ${(p.prob * 100).toFixed(2)}%)`) // Ordenamos as previsões por probabilidade

console.log(results)