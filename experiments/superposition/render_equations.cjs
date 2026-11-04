const katex=require('katex');
const fs=require('fs');
const formulas={"task": "\\begin{gathered}\\mathbf x\\xrightarrow{W}\\mathbf h\\xrightarrow{W^{\\mathsf T},\\,\\mathbf b}\\hat{\\mathbf x}\\\\\\mathbf x,\\hat{\\mathbf x}\\in\\mathbb R^n,\\quad\\mathbf h\\in\\mathbb R^m,\\quad m<n\\end{gathered}", "encoder": "\\begin{gathered}\\mathbf h=W\\mathbf x=\\sum_{i=1}^n x_i\\mathbf w_i\\\\W\\in\\mathbb R^{m\\times n}\\end{gathered}", "linear": "\\hat{\\mathbf x}_{\\mathrm{linear}}=W^{\\mathsf T}W\\mathbf x+\\mathbf b", "relu": "\\hat{\\mathbf x}_{\\mathrm{ReLU}}=\\operatorname{ReLU}(W^{\\mathsf T}W\\mathbf x+\\mathbf b)", "reludef": "\\operatorname{ReLU}(t)=\\max(0,t)", "input": "\\begin{gathered}x_i=z_i u_i,\\quad S=1-p\\\\z_i\\sim\\operatorname{Bernoulli}(p)\\\\u_i\\sim\\operatorname{Uniform}(0,1)\\end{gathered}", "loss": "\\mathcal L=\\mathbb E_{\\mathbf x}\\!\\left[\\frac1n\\sum_{i=1}^{n} I_i(x_i-\\hat x_i)^2\\right]", "example": "\\begin{gathered}W=\\begin{bmatrix}1&-1\\end{bmatrix},\\quad h=x_1-x_2\\\\\\hat{\\mathbf x}=\\begin{bmatrix}\\max(0,h)\\\\\\max(0,-h)\\end{bmatrix}\\end{gathered}", "solo": "\\begin{gathered}\\begin{bmatrix}a\\\\0\\end{bmatrix}\\mapsto a\\mapsto\\begin{bmatrix}a\\\\0\\end{bmatrix}\\\\\\begin{bmatrix}0\\\\a\\end{bmatrix}\\mapsto-a\\mapsto\\begin{bmatrix}0\\\\a\\end{bmatrix}\\end{gathered}", "collision": "\\begin{bmatrix}a\\\\a\\end{bmatrix}\\mapsto0\\mapsto\\begin{bmatrix}0\\\\0\\end{bmatrix}", "count": "N_{\\mathrm{represented}}=\\#\\{i:\\lVert\\mathbf w_i\\rVert_2>0.5\\}", "ratio": "\\begin{gathered}\\mathcal L_{\\mathrm{constant}}=\\left(\\frac1n\\sum_i I_i\\right)\\left(\\frac p3-\\frac{p^2}4\\right)\\\\R=\\frac{\\widehat{\\mathcal L}_{\\mathrm{test}}}{\\mathcal L_{\\mathrm{constant}}}\\end{gathered}", "importance": "I_i=0.7^{\\,i-1},\\qquad i=1,\\ldots,20"};
fs.writeFileSync('reports/superposition/src/content/shared/equations.json',JSON.stringify(Object.fromEntries(Object.entries(formulas).map(([id,tex])=>[id,{tex,html:katex.renderToString(tex,{output:'htmlAndMathml',displayMode:true,throwOnError:true})}]))));

// Bundle the exact matching KaTeX fonts; no CDN or system-font dependency.
const path=require('path');
const dist=path.dirname(require.resolve('katex'));
let css=fs.readFileSync(path.join(dist,'katex.min.css'),'utf8');
const expectedFaces=(css.match(/@font-face/g)||[]).length;
css=css.replace(/src:[^;}]+(?=[;}])/g,src=>{
 const match=src.match(/url\(([^)]+\.woff2)\)/);
 if(!match)return src;
 const data=fs.readFileSync(path.join(dist,match[1].replace(/["']/g,''))).toString('base64');
 return `src:url(data:font/woff2;base64,${data}) format("woff2")`;
});
if((css.match(/@font-face/g)||[]).length!==expectedFaces) throw new Error('Font-face declarations were lost during embedding');
css=css.replace('body{counter-reset:katexEqnNo mmlEqnNo}', '.study{counter-reset:katexEqnNo mmlEqnNo}');
fs.writeFileSync('reports/superposition/src/content/shared/katex.css','/* KaTeX 0.16.22, MIT License; see katex-LICENSE.txt. Fonts embedded for offline use. */\n'+css);
fs.copyFileSync(path.join(dist,'../LICENSE'),'reports/superposition/src/content/shared/katex-LICENSE.txt');
