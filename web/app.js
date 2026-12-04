'use strict';
const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const state = {config: null, reports: null, inputs: null, organ: 'heart', stale: false, busy: false, page: 'assessment'};
const escapeHTML = (value) => String(value).replace(/[&<>"']/g, char => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
const percent = value => `${(value * 100).toFixed(1)}%`;
const points = value => `${value >= 0 ? '+' : '−'}${Math.abs(value * 100).toFixed(2)} pp`;
const modelName = value => value.replace(/^Best: /, '').replaceAll('_', ' ').replace('Target Centric', 'Target-centric');
function showError(message) { $('#global-error').textContent = message; $('#global-error').hidden = !message; }
function setPage(page) {
  state.page = page;
  const titles = {assessment: ['Risk assessment', 'Explore how organ-specific and cross-organ inputs shape model predictions.'], explainability: ['Explainability', 'Inspect the features and organ contributions behind the trained models.'], performance: ['Model performance', 'Review held-out evaluation results and cross-organ disease associations.']};
  $$('.page').forEach(el => { el.hidden = el.id !== `${page}-page`; });
  $$('.nav-item').forEach(el => { el.classList.toggle('active', el.dataset.page === page); el.setAttribute('aria-current', el.dataset.page === page ? 'page' : 'false'); });
  $('#page-title').textContent = titles[page][0]; $('#breadcrumb').textContent = titles[page][0]; $('#page-description').textContent = titles[page][1];
}
function renderInputs() {
  $('#input-groups').innerHTML = state.config.groups.map((group, i) => `<details class="input-group" ${i === 0 ? 'open' : ''}><summary>${escapeHTML(group.name)}</summary><div class="field-grid">${group.fields.map(field => {
    let control;
    if (field.key === 'Sex_1M_2F' || field.key === 'Insulin_Use') {
      const options = field.key === 'Sex_1M_2F' ? [[1,'Male'],[2,'Female']] : [[0,'No'],[1,'Yes']];
      control = `<select id="field-${field.key}" name="${field.key}" required>${options.map(([value, label]) => `<option value="${value}" ${value === field.default ? 'selected' : ''}>${label}</option>`).join('')}</select>`;
    } else {
      control = `<input id="field-${field.key}" name="${field.key}" type="number" inputmode="decimal" value="${field.default}" min="${field.min}" max="${field.max}" step="any" required aria-describedby="unit-${field.key}">`;
    }
    const wide = ['Insulin_Use','hs_CRP','ACR','Liver_Fat_CAP_dB_m','Waist_Circumference_cm'].includes(field.key);
    return `<div class="field ${wide ? 'wide' : ''}"><label for="field-${field.key}">${escapeHTML(field.label)}</label><div class="input-wrap">${control}</div><span class="unit" id="unit-${field.key}">${escapeHTML(field.unit)}</span></div>`;
  }).join('')}</div></details>`).join('');
  // Open the relevant section before native validation focuses its field.
  $('#patient-form').addEventListener('invalid', event => { event.target.closest('details').open = true; }, true);
}
function readInputs() { return Object.fromEntries([...new FormData($('#patient-form'))].map(([key, value]) => [key, value === '' ? null : Number(value)])); }
function isSample(inputs) { return state.config.groups.every(group => group.fields.every(field => inputs[field.key] === field.default)); }
function markEdited() {
  const current = readInputs();
  state.stale = state.inputs !== null && JSON.stringify(current) !== JSON.stringify(state.inputs);
  $('#profile-type').textContent = isSample(current) ? 'Sample profile' : 'Custom profile';
  $('#input-status').textContent = state.stale ? 'Inputs changed. Run assessment to update the displayed results.' : isSample(current) ? 'All fields are prefilled with a sample patient.' : 'Custom values are used only in this local session.';
  $('#result-state').textContent = state.stale ? 'Inputs changed · rerun' : state.reports ? 'Assessment complete' : 'Awaiting assessment';
  $('#result-state').className = `small-tag ${state.stale ? 'stale' : state.reports ? 'complete' : ''}`;
  $('#export').disabled = !state.reports || state.stale || state.busy;
}
function renderTabs() {
  $('#organ-tabs').innerHTML = state.config.organs.map(organ => `<button type="button" role="tab" id="tab-${organ.key}" aria-controls="prediction-detail" aria-selected="${organ.key === state.organ}" tabindex="${organ.key === state.organ ? '0' : '-1'}" data-organ="${organ.key}">${escapeHTML(organ.name)}</button>`).join('');
}
function selectOrgan(organ) { state.organ = organ; renderTabs(); if (state.reports) renderResults(); }
function renderResults() {
  const report = state.reports[state.organ];
  $('#empty-state').hidden = true;
  $('#prediction-detail').hidden = false;
  $('#prediction-detail').setAttribute('role','tabpanel');
  $('#prediction-detail').setAttribute('aria-labelledby',`tab-${state.organ}`);
  $('#prediction-detail').innerHTML = `<div class="detail-intro"><div><h3>${escapeHTML(report.name)} · ${escapeHTML(report.endpoint.replace(/ Risk$/, ''))}</h3><p>Same patient. Two perspectives on predicted risk.</p></div></div><div class="score-grid"><div class="score-block"><div class="score-label">Layer 1 · Organ alone</div><div class="score-value">${(report.layer1_risk*100).toFixed(1)}<small>%</small></div><div class="score-track"><span style="width:${report.layer1_risk*100}%"></span></div><p class="model-name">${escapeHTML(modelName(report.layer1_model))}</p></div><div class="score-block enhanced"><div class="score-label">Layer 2 · All organs</div><div class="score-value">${(report.layer2_risk*100).toFixed(1)}<small>%</small></div><div class="score-track"><span style="width:${report.layer2_risk*100}%"></span></div><p class="model-name">${escapeHTML(modelName(report.layer2_model))}</p></div></div><div class="delta-strip"><p>Change with cross-organ inputs<small>Layer 2 minus Layer 1 · percentage points</small></p><span class="delta-number ${report.delta<0 ? 'down' : ''}">${points(report.delta).replace(' pp','')} <small>pp</small></span></div>`;
  $('#comparison-panel').hidden = false;
  $('#comparison-body').innerHTML = Object.values(state.reports).map(r => `<tr class="${r.organ_key === state.organ ? 'selected' : ''}"><td><button class="table-organ" data-organ="${r.organ_key}" type="button">${escapeHTML(r.name)}<small>${escapeHTML(r.endpoint)}</small></button></td><td>${percent(r.layer1_risk)}</td><td><span class="mini-number">${percent(r.layer2_risk)}</span></td><td>${points(r.delta)}</td></tr>`).join('');
  $('#pairwise-panel').hidden = false;
  const previous = $('#pair-organ').value;
  $('#pair-organ').innerHTML = Object.keys(report.pairwise_scores).map(name => `<option value="${name}">${name}</option>`).join('');
  if (report.pairwise_scores[previous]) $('#pair-organ').value = previous;
  $('#pairwise-description').textContent = `${report.name} as target · one external organ at a time`;
  $('#pairwise-body').innerHTML = Object.entries(report.pairwise_scores).map(([name, pair]) => `<tr><td>${escapeHTML(report.name)} + ${escapeHTML(name)}</td><td>${percent(pair.risk_prob)}</td><td>${points(pair.delta)}</td></tr>`).join('');
  renderPair(); markEdited();
}
function renderPair() {
  const report = state.reports[state.organ];
  const other = $('#pair-organ').value;
  const pair = report.pairwise_scores[other];
  $('#pair-focus').innerHTML = `<div class="pair-focus"><div><h3>${escapeHTML(report.name)} + ${escapeHTML(other)}</h3><p>${escapeHTML(report.endpoint)} · selected input combination</p></div><div><div class="pair-value">${(pair.risk_prob*100).toFixed(1)}<small>%</small></div><div class="pair-delta">${points(pair.delta)} vs. Layer 1</div></div></div>`;
}
function galleryFigures(figures, container) {
  $(container).innerHTML = figures.map(figure => `<button class="figure-card" type="button" data-figure="${escapeHTML(figure.url)}" data-title="${escapeHTML(figure.title)}" aria-label="Enlarge ${escapeHTML(figure.title)}"><div class="figure-caption"><h2>${escapeHTML(figure.title)}</h2><span>Enlarge</span></div><div class="image-wrap"><img src="${escapeHTML(figure.url)}" alt="${escapeHTML(figure.title)}" loading="lazy"></div></button>`).join('');
}
function renderXAI() { const organ = state.config.organs.find(item => item.key === $('#xai-organ').value); galleryFigures(organ.figures, '#xai-gallery'); }
function renderMetrics() {
  $('#metrics-body').innerHTML = state.config.organs.map(organ => {
    const l1 = organ.metrics.find(row => row.Stage === 'Layer 1 Final Isolated');
    const l2 = organ.metrics.find(row => row.Stage === 'Layer 2 Final Cross-Organ');
    return `<tr><td>${escapeHTML(organ.name)}<small>${escapeHTML(organ.endpoint)}</small></td><td>${Number(l1.AUROC).toFixed(4)}</td><td>${Number(l2.AUROC).toFixed(4)}</td><td>${Number(l2.Recall).toFixed(4)}</td><td>${Number(l2.F1_Score).toFixed(4)}</td></tr>`;
  }).join('');
  galleryFigures(state.config.study_figures, '#study-gallery');
}
async function runAssessment(event) {
  event.preventDefault(); if (state.busy) return;
  const inputs = readInputs();
  const systolic = $('#field-Systolic_BP_mmHg');
  systolic.setCustomValidity('');
  if (inputs.Systolic_BP_mmHg <= inputs.Diastolic_BP_mmHg) {
    systolic.closest('details').open = true;
    systolic.setCustomValidity('Systolic pressure must be greater than diastolic pressure.'); systolic.reportValidity(); return;
  }
  state.busy = true; showError(''); $('#run').disabled = true; $('#load-demo').disabled = true; $('#export').disabled = true;
  $('#run').innerHTML = '<span class="spinner" aria-hidden="true"></span><span>Running saved models…</span>';
  $('#input-status').textContent = 'Running both models for all five organs. This may take a moment.';
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 120000);
  try {
    const response = await fetch('/api/predict', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({inputs}), signal:controller.signal});
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || 'Assessment failed.');
    state.reports = result.reports; state.inputs = result.inputs;
    renderResults();
  } catch(error) { showError(error.name === 'AbortError' ? 'The assessment timed out. Check the server terminal and try again.' : error.message); }
  finally {clearTimeout(timeout);state.busy = false; $('#run').disabled = false; $('#load-demo').disabled = false; $('#run').innerHTML='<svg viewBox="0 0 24 24"><path d="m9 5 10 7-10 7Z"/></svg><span>Run assessment</span>'; markEdited();}
}
function exportResults() {
  if (!state.reports || state.stale) return;
  const data = {project:'Organ Crosstalk', generated_at:new Date().toISOString(), note:'Research model predictions. Not a diagnosis. Pairwise differences are not causal effects or measured errors.', ...{inputs:state.inputs,reports:state.reports}};
  const link = document.createElement('a'); const url = URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
  link.href=url; link.download='organ-crosstalk-assessment.json'; link.click(); setTimeout(()=>URL.revokeObjectURL(url),1000);
}
async function initialize() {
  $('#run').disabled=true;
  try {
    const response=await fetch('/api/config'); if(!response.ok)throw new Error('Could not load the local model configuration.');
    state.config=await response.json(); renderInputs();renderTabs();
    $('#xai-organ').innerHTML=state.config.organs.map(organ=>`<option value="${organ.key}">${organ.name}</option>`).join('');
    renderXAI();renderMetrics();$('#run').disabled=false;
    $('#patient-form').addEventListener('submit',runAssessment);
    $('#patient-form').addEventListener('input',()=>{$('#field-Systolic_BP_mmHg').setCustomValidity('');markEdited();});
    $('#load-demo').addEventListener('click',()=>{$('#patient-form').reset();$('#field-Systolic_BP_mmHg').setCustomValidity('');showError('');markEdited();});
    $('#pair-organ').addEventListener('change',renderPair);
    $('#xai-organ').addEventListener('change',renderXAI);
    $('#export').addEventListener('click',exportResults);
    $('#organ-tabs').addEventListener('keydown',event=>{
      if(!['ArrowLeft','ArrowRight','Home','End'].includes(event.key))return;
      event.preventDefault();const keys=state.config.organs.map(o=>o.key);let index=keys.indexOf(state.organ);
      index=event.key==='Home'?0:event.key==='End'?keys.length-1:(index+(event.key==='ArrowRight'?1:-1)+keys.length)%keys.length;
      selectOrgan(keys[index]);$(`#tab-${keys[index]}`).focus();
    });
  } catch(error) {showError(`${error.message} Keep the local server running and refresh this page.`);}
}
$$('.nav-item').forEach(button=>button.addEventListener('click',()=>setPage(button.dataset.page)));
document.addEventListener('click',event=>{
  const tab=event.target.closest('[data-organ]');if(tab&&state.config)selectOrgan(tab.dataset.organ);
  const figure=event.target.closest('[data-figure]');if(figure){$('#figure-image').src=figure.dataset.figure;$('#figure-image').alt=figure.dataset.title;$('#figure-title').textContent=figure.dataset.title;$('#figure-dialog').showModal();}
});
$('#close-figure').addEventListener('click',()=>$('#figure-dialog').close());
$('#figure-dialog').addEventListener('click',event=>{if(event.target===$('#figure-dialog'))$('#figure-dialog').close();});
initialize();
