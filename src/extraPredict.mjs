import * as board from './boardModel.mjs';import * as ac from './acModel.mjs';
export const bundles={board,ac};
export function predict(kind,row){const {model}=bundles[kind];const votes=model.trees.map(tree=>{let i=0;while(tree[i][0]>=0){const [f,t,l,r]=tree[i];i=Math.fround(row[model.features[f]])<=t?l:r;}return model.classes[tree[i][4]]});const counts=Object.fromEntries(model.classes.map(c=>[c,votes.filter(v=>v===c).length]));const label=model.classes.reduce((a,b)=>counts[b]>counts[a]?b:a);return {label,votes,counts,agreement:counts[label]/votes.length}}
export function scenario(kind,id){let h=0;for(const c of String(id))h=(h*31+c.charCodeAt(0))>>>0;const s=bundles[kind].scenarios;return s[h%s.length]}
