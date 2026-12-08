"""Project-scoped, nonmodal routes into the existing reviewed workflows."""
from __future__ import annotations

import json

from PySide6.QtCore import QTimer

from matwork.models import Structure


class WorkflowRoutesMixin:
    def _workflow(self, kind, factory, *, parameters=False, connection=False):
        scope = (self._project_id, self._structure.id if self._structure else None, kind)
        if connection:
            scope += (getattr(self, '_ai_connection_revision', 0),)
        if parameters:
            scope += (json.dumps(self._capture_parameters(), sort_keys=True, default=str),)
        cache = self._workflow_cache
        if scope not in cache:
            cache[scope] = factory()
            cache[scope]._uses_ai_connection = connection
        return cache[scope]

    def _present_workflow(self, dialog, title):
        self.assistant_host.open_workflow(dialog, title)
        self.content_stack.setCurrentWidget(self.assistant_page)
        self.page_label.setText(title)

    def _workflow_finished(self, dialog, result):
        if self.content_stack.currentWidget() is self.assistant_page:
            self._apply_work_mode('model')

    def _pause_workflow_for_context_change(self):
        if hasattr(self, 'assistant_host'):
            self.assistant_host.close_current()

    def _save_workflow_structure(self, dialog, project_id):
        structure = dialog.structure
        if structure is None:
            return
        parent_id = structure.parent_id

        def saved(record):
            if project_id != self._project_id:
                return
            result = record if isinstance(record, Structure) else Structure.model_validate(record)
            if parent_id:
                self._redo_targets[parent_id] = result.id
            self._structures[result.id] = result
            self._set_structure(result)
            self.refresh_structures(result.id)
            self._apply_work_mode('model')

        self._async('保存结构版本', lambda: self.service.save_structure(project_id, structure), saved)

    def build_with_ai(self, prompt=None):
        if not self._require_project():
            return
        from matwork.ui.workflows import StructureBuilderDialog, active_client
        try:
            project_id = self._project_id
            use_current = bool(getattr(self, 'assistant_target', None)
                               and self.assistant_target.currentData() == 'current' and self._structure)

            def create():
                connection_error = None
                try:
                    client = active_client(self)
                except ValueError as error:
                    client = None
                    connection_error = str(error)
                dialog = StructureBuilderDialog(self, client, use_current_structure=use_current)
                if connection_error:
                    dialog.status.setText('AI连接尚未就绪：' + connection_error + '。可继续使用本地理论搭建。')
                dialog.accepted.connect(lambda: self._save_workflow_structure(dialog, project_id))
                return dialog

            dialog = self._workflow('build-current' if use_current else 'build-new', create, connection=True)
            self._present_workflow(dialog, '结构搭建')
            if isinstance(prompt, str) and prompt.strip():
                dialog.query.setText(prompt.strip())
                QTimer.singleShot(0, lambda: dialog.generate.click()
                                  if self.assistant_host.current_workflow is dialog else None)
        except Exception as error:
            self._show_error('一句话搭建结构', str(error))

    def open_modeling_tools(self, operation='crystal'):
        if not self._require_project():
            return
        from matwork.ui.modeling import ModelingDialog
        if not isinstance(operation, str):
            operation = 'crystal'
        try:
            project_id = self._project_id

            def create():
                dialog = ModelingDialog(self, operation=operation)
                dialog.accepted.connect(lambda: self._save_workflow_structure(dialog, project_id))
                return dialog

            dialog = self._workflow('manual-' + operation, create)
            self._present_workflow(dialog, '手动建模')
        except Exception as error:
            self._show_error('结构工具', str(error))

    def _parameter_advice(self, diagnosis, *, auto_generate=False):
        if not self._require_structure():
            return
        from matwork.ui.workflows import ParameterAdviceDialog, active_client
        try:
            if self.engine_combo.currentData() != 'qe':
                raise ValueError('参数建议和SCF辅助适用于Quantum ESPRESSO，请先选择DFT / QE。')
            selected = next((run for run in self._runs if run.get('id') == self._selected_run), None)
            if diagnosis and selected and (selected.get('engine') != 'qe'
                                           or selected.get('structure_id') != self._structure.id):
                raise ValueError('当前日志属于另一引擎或结构版本，请先选择该任务的输入结构。')
            if diagnosis and not self.log_text.toPlainText().strip():
                raise ValueError('请先选择QE任务，或导入QE日志。')
            project_id, structure_id = self._project_id, self._structure.id

            def create():
                try:
                    client = active_client(self)
                except ValueError:
                    client = None
                dialog = ParameterAdviceDialog(self, client=client, diagnosis=diagnosis)

                def accepted():
                    if (project_id == self._project_id and self._structure
                            and structure_id == self._structure.id and dialog.accepted_settings is not None):
                        self._apply_qe_settings(dialog.accepted_settings)

                dialog.accepted.connect(accepted)
                return dialog

            kind = 'diagnosis-' + str(self._selected_run) if diagnosis else 'parameters'
            dialog = self._workflow(kind, create, parameters=True, connection=True)
            self._present_workflow(dialog, '收敛分析' if diagnosis else '参数建议')
            if not diagnosis and self.assistant_mode.currentData() == 'parameters':
                prompt = self.structure_ai_prompt.toPlainText().strip()
                if prompt:
                    dialog.query.setText(prompt)
            if auto_generate:
                QTimer.singleShot(0, lambda: dialog.propose()
                                  if self.assistant_host.current_workflow is dialog else None)
        except Exception as error:
            self._show_error('SCF收敛辅助' if diagnosis else '参数建议', str(error))

    def open_research(self):
        if not self._require_project():
            return
        from matwork.ui.research import ResearchDialog
        try:
            dialog = self._workflow('research', lambda: ResearchDialog(self), parameters=True, connection=True)
            self._present_workflow(dialog, '一句话研究')
            if self.assistant_mode.currentData() == 'research':
                prompt = self.structure_ai_prompt.toPlainText().strip()
                if prompt:
                    dialog.question.setText(prompt)
        except Exception as error:
            self._show_error('一句话研究', str(error))

    def open_convergence_study(self):
        if not self._require_structure():
            return
        from matwork.ui.study import ConvergenceStudyDialog
        try:
            dialog = self._workflow('convergence-study', lambda: ConvergenceStudyDialog(self), parameters=True)
            self._present_workflow(dialog, '参数收敛研究')
        except Exception as error:
            self._show_error('参数收敛研究', str(error))
