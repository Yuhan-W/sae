import React from "react";
import {
  RichNarrative,
  Section,
  SectionNavigator,
  DataComponent,
  useDataApp,
} from "../../data-app-public.jsx";
import {
  Geometry,
  MainResults,
  Phase,
  Reliability,
} from "./views/index.jsx";
import equations from "../shared/equations.json";
import "./dashboard.css";
import "../shared/katex.css";
function Text({ id, children }) {
  return <RichNarrative id={id} value={children} />;
}
function Math({ id }) {
  return (
    <div
      className="study-equation"
      dangerouslySetInnerHTML={{ __html: equations[id].html }}
    />
  );
}
export function DashboardContent() {
  const { snapshot } = useDataApp();
  const rows = (id) => snapshot.queries[id]?.rows || [];
  return (
    <article
      className="study"
      aria-label="Toy Models of Superposition: question, model, and evidence"
    >
      <h1 className="study-sr">
        Toy Models of Superposition: understanding the reproduction
      </h1>
      <div id="question" className="study-anchor">
      <Section id="study-question-heading" title="Can a model represent more features than it has dimensions?" spacing="none">
        <Text id="study-question">{`Suppose an input contains many independent signals—such as the strengths of 20 different features—but the model has only five numbers in which to store them. We ask it to reconstruct the original signals from this compressed representation. **Which features does it keep, what does it lose, and does the answer change when each feature is usually absent?**\n\nThis is the question tested by *Toy Models of Superposition*. Here the “features” are known synthetic input coordinates, so we can inspect their learned representations directly. This reproduction studies the model that creates superposition; SAE recovery is a later experiment.`}</Text>
        <Math id="task" />

      </Section>
      </div>
      <SectionNavigator placement="inline" label="Reading guide" sections={[
        { id: "question", label: "Research question" },
        { id: "model", label: "1. Model and objective" },
        { id: "mechanism", label: "2. Sharing mechanism" },
        { id: "experiments", label: "3. Experimental evidence" },
        { id: "limits", label: "4. Limits and interpretation" },
        { id: "verification", label: "5. Methods and verification" },
      ]} />
      <div id="model" className="study-anchor">
      <Section id="study-model-heading" title="1. What exactly is the model learning?">
        <Text id="study-model">{`The input vector contains one nonnegative value per feature. A feature can be absent (zero) or present with a strength between zero and one. Each coordinate is sampled independently. The occurrence probability tells us how often a feature is present; sparsity is the probability that it is zero.`}</Text>
        <Math id="input" />
        <Section columns={2} spacing="none">
          <div>
            <Text id="study-encoder">{`### Compress the input\n\nThe model learns a matrix whose columns are feature vectors in the smaller hidden space. The hidden representation is their weighted sum: each active input adds its feature vector. There is no hidden-layer activation. Here, n is the number of input features and m is the number of hidden dimensions.`}</Text>
            <Math id="encoder" />
          </div>
          <div>
            <Text id="study-decoder">{`### Reconstruct the input\n\nBoth models decode with the transpose of that same matrix and an output bias. The comparison changes one thing: whether negative output values are set to zero by ReLU.`}</Text>
            <Math id="linear" />
            <Math id="relu" />
            <Math id="reludef" />
          </div>
        </Section>
        <Text id="study-objective">{`### What counts as a good reconstruction?\n\nTraining minimizes squared reconstruction error, weighted by each feature’s importance. A larger importance means mistakes on that coordinate are more costly. The expectation averages over randomly generated inputs; the loss also averages over the n features.`}</Text>
        <Math id="loss" />
        <Text id="study-superposition-definition">{`**Superposition means that more features are represented than the hidden space has dimensions, so their directions necessarily overlap.** Storing five independent features in two dimensions cannot give each one its own orthogonal direction. Overlap introduces interference: one active feature can affect another feature’s reconstruction.\n\nThe scientific question is whether sparse inputs make that trade-off worthwhile—and whether the output ReLU helps filter the interference. A small reconstruction error alone is insufficient evidence: sparse inputs are also easier to predict as mostly zero.`}</Text>
      </Section>
      </div>
      <div id="mechanism" className="study-anchor">
      <Section id="study-mechanism-heading" title="2. Why could sharing a dimension ever work?">
        <Text id="study-mechanism">{`Start with two nonnegative features and a single hidden number. Encode the first feature positively and the second negatively, using opposite directions. For this worked example the output bias is zero.`}</Text>
        <Math id="example" />
        <Text id="study-solo">{`When only one feature is present, its sign identifies which feature it was. The output ReLU reconstructs both single-feature inputs exactly:`}</Text>
        <Math id="solo" />
        <Text id="study-collision">{`But if both features have the same strength, they cancel. The compressed number cannot distinguish this input from an all-zero input:`}</Text>
        <Math id="collision" />
        <Text id="study-transition">{`That is the trade-off: **more features can share limited space, at the cost of errors when their activity interferes.** Independent sparse features collide less often. This algebra explains a possible mechanism; it does not prove that training will discover it. The experiments below test what is actually learned.`}</Text>
      </Section>
      </div>
      <div id="experiments" className="study-anchor">
      <Section id="study-experiments-heading" title="3. Does training discover shared representations?">
        <Text id="study-geometry-intro">{`First look at a small trained model: five input features compressed into two hidden dimensions. Each arrow below is one learned feature vector. A nearly zero vector means the model has largely dropped that feature. At the default sparse condition, seed 0 represents all five features. Choose “Every input” to compare the dense condition, where only two survive.\n\nSelect an arrow or feature button to inspect it. The input controls then show what that **fixed trained model** reconstructs when one or two features are activated. Changing the input does not train a new model.`}</Text>
        <Geometry rows={rows("geometry")} />
        <Text id="study-main-intro">{`### Move beyond a single illustrative run\n\nThe main comparison uses 20 input features, five hidden dimensions, and decreasing feature importance. Both model types use the same importance schedule and paired random streams, with five independent training seeds per condition.`}</Text>
        <Math id="importance" />
        <Text id="study-measures">{`We measure two different things. **Represented feature count** asks how many feature vectors have substantial length. The primary threshold is 0.5; the control also checks 0.25 and 0.75 so the conclusion does not rest on one cutoff.`}</Text>
        <Math id="count" />
        <Text id="study-relative-error">{`**Relative reconstruction error** asks how well the learned model predicts the original inputs compared with the best constant prediction. We divide held-out weighted MSE by that constant predictor’s expected MSE. Thus 1 means constant-prediction performance, 0 means perfect reconstruction, and lower is better. This normalization makes different sparsity conditions comparable.`}</Text>
        <Math id="ratio" />
        <DataComponent
          id="study-main-finding"
          queryId="main"
          kind="narrative"
          variant="card"
          title="Result across five seeds"
          sourceRows={rows("main")}
          displayRows={rows("main")}
        >
          <Text id="study-main-result">{`At 1% feature occurrence, all five ReLU runs represent **10–12 features in five dimensions**, compared with five at dense input. Their mean relative error is **0.0324**, versus **0.1669** for the linear model. The increase in represented features is accompanied by better reconstruction, rather than merely a different arrangement of weights.\n\nUse the measure selector to inspect both parts of that claim. The table below the plot shows the full seed range at a selected condition; individual runs and threshold sensitivity remain available on demand.`}</Text>
        </DataComponent>
        <MainResults rows={rows("main")} />
      </Section>
      </div>
      <div id="limits" className="study-anchor">
      <Section id="study-limits-heading" title="4. When does sharing fail to emerge?">
        <Text id="study-phase-intro">{`Sparsity is only one part of the trade-off. A model may prefer to keep one important feature and sacrifice a less important one. To isolate that choice, we return to two input features and one hidden dimension, then vary feature occurrence and the second feature’s importance relative to the first.\n\nEach cell below contains ten random-start runs. A “shared” run has two substantial, oppositely signed weights. The percentage describes **what this optimizer found within its training budget**, rather than a proven globally optimal phase. Click a cell to inspect its complete outcome distribution.`}</Text>
        <Phase
          rows={rows("phase")}
          diagnostic={rows("diagnostic")}
          quadrature={rows("quadrature")}
        />
        <Text id="study-conclusion">{`### What can we conclude?\n\nThe basic sparsity result is supported: in this controlled model, ReLU enables more input features to share a smaller representation and improves reconstruction across independent runs. The small geometric example makes that sharing directly visible.\n\n**The phase diagram is only partially reproduced.** At equal importance and 1% occurrence, four of ten random starts remain in suboptimal, predominantly one-feature solutions. Longer training does not recover the shared solution in those four runs. A targeted antipodal-start diagnostic succeeds in ten of ten training streams, supporting initialization sensitivity. This is a limitation of the reproduction, and does not justify claiming a precise optimal phase boundary.`}</Text>
      </Section>
      </div>
      <div id="verification" className="study-anchor">
      <Section id="study-verification-heading" title="5. How reliable is this evidence?">
        <Text id="study-verification">{`The primary evidence contains 940 trained models: 80 in the main comparison, 50 in the geometric example, and 810 in the importance sweep. All seeds are retained. Predictions are evaluated on 65,536 fresh inputs per model. Implementation checks compare forward values, gradients and loss normalization with the author’s formulation; a complete eight-model training group was also replayed exactly on the same CPU environment.\n\nThe continuation audit extends 60 prespecified models by another 10,000 steps. Before and after checkpoints use identical fresh test inputs. It tests training-budget sensitivity; it cannot certify global optimality.`}</Text>
        <Reliability audit={rows("audit")} />
        <details className="study-disclosure">
          <summary>
            Training settings, reference differences, and reproducibility
          </summary>
          <Text id="study-methods">{`The model uses CPU float32, AdamW, learning rate 0.001, weight decay 0.01, batch size 512 and 10,000 primary training steps. Main and geometry seeds are 0–4; phase seeds are 0–9.\n\nThe main comparison follows the paper’s 20-to-5 setup. The geometric example follows the author notebook’s five-to-two setup with importance decreasing as 0.9 to the zero-based feature index. The phase sweep uses a documented 9×9 logarithmic grid.\n\nDifferences from the reference include batch 512 rather than the notebook default 1,024, per-model Xavier initialization rather than initialization of the entire instance tensor, CPU execution, explicit local seeds and fresh test streams. We retain all ten phase seeds rather than discarding the worst run. These choices and the supplementary diagnostics are documented in the protocol and comparison.\n\nThe saved experiment bundle contains configurations, seeds, checkpoints, optimizer/RNG states, training traces, all per-run metrics, implementation checks, continuation results and reproduction commands. No archived grayscale results are reused as new evidence.\n\n[Paper: Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html) · [Pinned author notebook](https://github.com/anthropics/toy-models-of-superposition/blob/562710e079704b84a132b640db134d4cebe22466/toy_models.ipynb). Code and analysis were authored with Codex assistance; these checks do not constitute independent peer review.`}</Text>
        </details>
      </Section>
      </div>
    </article>
  );
}
