"""Offline data selection with explicit species mapping and provenance."""
from __future__ import annotations

import html

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QVBoxLayout,
)

from matwork.science.library import canonical_functional, matched_ids
from matwork.ui.workflows import ReviewDialog


class AssetLibraryDialog(ReviewDialog):
    def __init__(self, service, structure=None, functional='PBE', parent=None, mode='qe'):
        super().__init__('内置计算资料库', parent)
        self.service, self.structure = service, structure
        self.mode = mode
        self.result_assets, self.applied_mapping, self.applied_functional = [], {}, None
        self.items, self.selected_ids = [], set()
        self._updating = False
        self.resize(1100, 680)
        heading = self.body.itemAt(0).widget()
        self.body.removeWidget(heading)
        header = QHBoxLayout()
        header.addWidget(heading)
        header.addStretch(1)
        self.coverage_button = QPushButton('元素周期表')
        self.coverage_button.setProperty('quiet', True)
        self.coverage_button.setEnabled(False)
        self.coverage_button.clicked.connect(self.show_coverage)
        self.coverage_button.setVisible(mode != 'lammps')
        header.addWidget(self.coverage_button)
        self.body.insertLayout(0, header)
        bar = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setClearButtonEnabled(True)
        self.search.setPlaceholderText('搜索元素、名称或版本')
        self.search.textChanged.connect(self.refresh_rows)
        self.xc = QComboBox()
        for text, value in [('PBE · GGA', 'PBE'), ('PBEsol · GGA', 'PBESOL'), ('LDA · PW', 'PW'), ('全部资料', None)]:
            self.xc.addItem(text, value)
        index = self.xc.findData(canonical_functional(functional))
        self.xc.setCurrentIndex(max(0, index))
        if mode == 'lammps':
            self.xc.setCurrentIndex(self.xc.count() - 1)
            self.xc.setEnabled(False)
        self.xc.currentIndexChanged.connect(self._functional_changed)
        self.family = QComboBox()
        self.family.addItem('自动 · 优先NC', None)
        self.family.addItem('PseudoDojo · NC', 'dojo')
        self.family.addItem('SSSP · 效率', 'sssp')
        self.family.currentIndexChanged.connect(self._functional_changed)
        self.family.setVisible(mode != 'lammps')
        self.only_current = QCheckBox('仅当前结构元素')
        self.only_current.setChecked(structure is not None)
        self.only_current.setEnabled(structure is not None)
        self.only_current.toggled.connect(self.refresh_rows)
        bar.addWidget(self.search, 1)
        bar.addWidget(self.xc)
        bar.addWidget(self.family)
        bar.addWidget(self.only_current)
        self.body.addLayout(bar)
        content = QSplitter(Qt.Orientation.Horizontal)
        content.setChildrenCollapsible(False)
        self.table = QTableWidget(0, 6)
        self.table.setShowGrid(False)
        self.table.setMinimumWidth(400)
        self.table.verticalHeader().setDefaultSectionSize(36)
        self.table.setHorizontalHeaderLabels(['选择', '资料', '泛函 / 方法', '推荐波函数截断', '价电子', '许可'])
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for column, width in [(0, 48), (2, 110), (3, 155), (4, 65), (5, 130)]:
            self.table.setColumnWidth(column, width)
        self.table.setColumnHidden(5, True)
        self.table.itemChanged.connect(self._selection_changed)
        self.table.currentCellChanged.connect(self._detail)
        content.addWidget(self.table)
        self.detail = QTextBrowser()
        self.detail.setObjectName('libraryDetail')
        self.detail.setMinimumWidth(240)
        self.detail.setOpenExternalLinks(True)
        content.addWidget(self.detail)
        content.setSizes([740, 300])
        self.body.addWidget(content, 1)
        note = QLabel('离线可用 · 建议截断能需通过收敛测试 · 自定义物种请核对赝势')
        note.setToolTip('元素覆盖不代表任意体系已验证；回填更新物种映射和泛函，截断能在参数建议中审阅。')
        note.setWordWrap(True)
        note.setProperty('role', 'muted')
        self.body.addWidget(note)
        self.match_button = QPushButton('匹配当前结构')
        self.match_button.setEnabled(structure is not None)
        self.match_button.clicked.connect(self.match_structure)
        self.register_button = QPushButton('仅加入资产库')
        self.register_button.clicked.connect(lambda: self.import_selected(False))
        self.apply_button = QPushButton('加入并回填映射')
        self.apply_button.setProperty('role', 'primary')
        self.apply_button.setEnabled(structure is not None)
        self.apply_button.clicked.connect(lambda: self.import_selected(True))
        actions = QHBoxLayout()
        actions.addWidget(self.match_button)
        actions.addStretch(1)
        actions.addWidget(self.register_button)
        self.footer.removeWidget(self.close_button)
        actions.addWidget(self.close_button)
        actions.addWidget(self.apply_button)
        self.body.addLayout(actions)
        self.body.addLayout(self.footer)
        QTimer.singleShot(0, self.load_catalog)

    def load_catalog(self):
        self.start_job(lambda _: self.service.library_catalog(), self._loaded, '读取离线资料',
                       (self.match_button, self.register_button, self.apply_button))

    def _loaded(self, catalog):
        self.items = catalog['items']
        self.coverage = catalog['coverage']
        self.coverage_button.setEnabled(True)
        self.refresh_rows()

    def _functional_changed(self):
        self.selected_ids.clear()
        self.refresh_rows()

    def refresh_rows(self, *_):
        text, xc = self.search.text().strip().casefold(), self.xc.currentData()
        available = {item['element'] for item in self.items if item['kind'] == 'pseudopotential' and (not xc or item['functional'] == xc)}
        self.coverage_button.setText(f'{len(available)}种元素 · 周期表')
        self.coverage_button.setToolTip('当前泛函的全部内置系列；点击查看文件覆盖')
        elements = {site.symbol for site in self.structure.sites} if self.structure else set()
        rows = [item for item in self.items if (not xc or item.get('functional') == xc)
                and (self.mode != 'lammps' or item['kind'] == 'potential')
                and (not self.family.currentData() or (item['id'].startswith('sssp-') if self.family.currentData() == 'sssp' else item['id'].startswith('nc-sr-')))
                and (not self.only_current.isChecked() or item['element'] in elements)
                and (not text or (item['element'].casefold() == text[8:] if text.startswith('element:') else
                                  text in f"{item['element']} {item['name']} {item['version']}".casefold()))]
        self._updating = True
        self.table.setRowCount(len(rows))
        for row, record in enumerate(rows):
            check = QTableWidgetItem()
            check.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsSelectable)
            check.setData(Qt.ItemDataRole.UserRole, record)
            check.setCheckState(Qt.CheckState.Checked if record['id'] in self.selected_ids else Qt.CheckState.Unchecked)
            self.table.setItem(row, 0, check)
            cutoff = record.get('cutoff_hints_ry', {}).get('normal')
            values = [record['name'], f"{record.get('functional')} · {record.get('pseudo_type', '')}" if record.get('functional') else 'Si SW',
                      f'{cutoff:g}Ry' if cutoff else '—', str(record.get('z_valence', '—')), record['license']]
            for column, value in enumerate(values, 1):
                self.table.setItem(row, column, QTableWidgetItem(value))
        self._updating = False
        self.status.setText(f'显示{len(rows)}项 · 已选{len(self.selected_ids)}项')
        self.detail.clear()
        if not rows:
            self.detail.setPlainText('当前筛选范围没有内置文件。可清除搜索、切换泛函或资料系列，也可以登记自己的UPF文件。')
        else:
            self.detail.setPlainText('选择文件，查看参数与来源。')

    def _selection_changed(self, item):
        if self._updating or item.column() != 0:
            return
        identity = item.data(Qt.ItemDataRole.UserRole)['id']
        if item.checkState() == Qt.CheckState.Checked:
            self.selected_ids.add(identity)
        else:
            self.selected_ids.discard(identity)
        self.status.setText(f'已选{len(self.selected_ids)}项；回填会更新这些物种的映射和所选泛函，其他参数保留。')

    def _detail(self, row, *_):
        cell = self.table.item(row, 0)
        if cell is None:
            return
        record = cell.data(Qt.ItemDataRole.UserRole)
        links = [('原始文件', record['source_url']), ('方法文献', record['citation_url']), ('许可', record['license_url'])]
        links.extend((f'原始方法{i}', url) for i, url in enumerate(record.get('family_citation_urls', []), 1))
        if record.get('report_url'):
            links.insert(1, ('验证报告', record['report_url']))
        color = self.palette().color(QPalette.ColorRole.Link).name()
        rendered = ''.join(f'<p><a style="color:{color};text-decoration:none" href="{html.escape(url, quote=True)}">{label} ↗</a></p>' for label, url in links)
        cutoff = record.get('cutoff_hints_ry', {}).get('normal')
        rho = record.get('rho_cutoff_ry')
        parameters = (f'<p>建议波函数截断　{cutoff:g}Ry</p>' if cutoff else '') + (f'<p>建议密度截断　{rho:g}Ry</p>' if rho else '')
        self.detail.setHtml(f"<p><b>{html.escape(record['name'])}</b></p>{parameters}<p>{html.escape(record['license'])}</p>{rendered}"
                            f"<p>{html.escape(' '.join(record.get('cautions', [])))}</p>"
                            f"<p><small>{html.escape(record['attribution'])}</small></p><small>SHA-256<br>{record['sha256']}</small>")

    def match_structure(self):
        try:
            if self.mode == 'lammps':
                if {site.symbol for site in self.structure.sites} != {'Si'}:
                    raise ValueError('当前MD执行模板只支持纯Si的SW势，不能用于GaAs或AlGaAs。')
                self.selected_ids = {'lammps-si-sw-1985'}
                self.refresh_rows()
                return
            mapping, missing = matched_ids(self.structure, self.xc.currentData(), family=self.family.currentData())
            self.selected_ids = set(mapping.values())
            self.refresh_rows()
            self.status.setText(f'已匹配{len(mapping)}种物种' + (' · 需单独配置：' + '、'.join(missing) if missing else ''))
            self.status.setToolTip('回填更新所选物种映射和泛函，截断能通过参数建议审阅后应用。')
            cautions = list(dict.fromkeys(note for item in self.items if item['id'] in self.selected_ids for note in item.get('cautions', [])))
            if cautions:
                self.detail.setPlainText('\n'.join(cautions))
        except ValueError as error:
            self.show_error('无法自动匹配', str(error))

    def import_selected(self, apply):
        if not self.selected_ids:
            self.status.setText('请先勾选资料，或匹配当前结构。')
            return
        identities = sorted(self.selected_ids)
        mapping = {}
        if apply:
            try:
                if self.mode == 'lammps':
                    if {site.symbol for site in self.structure.sites} != {'Si'}:
                        raise ValueError('当前MD模板只支持纯Si。')
                    mapping = {'potential': 'lammps-si-sw-1985'}
                else:
                    mapping, _ = matched_ids(self.structure, self.xc.currentData(), selected_ids=identities)
                mapping = {label: identity for label, identity in mapping.items() if identity in identities}
                if not mapping:
                    raise ValueError('所选资料没有当前结构与泛函可用的赝势；可使用“仅加入资产库”。')
            except ValueError as error:
                self.show_error('无法回填', str(error))
                return
        functional = self.xc.currentData()

        def done(records):
            self.result_assets = records
            if apply:
                lookup = {record['library_id']: record['asset']['id'] for record in records}
                self.applied_mapping = {label: lookup[identity] for label, identity in mapping.items()}
                self.applied_functional = functional
                self.accept()
            else:
                self.status.setText(f'已登记{len(records)}项，文件及来源已保存到用户资产库。')

        self.start_job(lambda _: self.service.import_library(identities), done, '校验并登记资料',
                       (self.match_button, self.register_button, self.apply_button, self.xc, self.table))

    def show_coverage(self):
        from ase.data import chemical_symbols
        dialog = QDialog(self)
        dialog.setWindowTitle('周期表 · 内置赝势覆盖')
        dialog.resize(1050, 650)
        layout = QVBoxLayout(dialog)
        label = QLabel('绿色：已内置当前泛函文件；灰色：尚未内置。点击元素筛选。H–Og均可建模，计算仍需匹配文件与物理方法。')
        label.setWordWrap(True)
        layout.addWidget(label)
        table = QTableWidget(10, 18)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        table.setHorizontalHeaderLabels([str(number) for number in range(1, 19)])
        table.setVerticalHeaderLabels(['1', '2', '3', '4', '5', '6', '7', '', '镧系', '锕系'])
        layout.addWidget(table, 1)
        periods = [[1] + [None] * 16 + [2], [3, 4] + [None] * 10 + list(range(5, 11)),
                   [11, 12] + [None] * 10 + list(range(13, 19)), list(range(19, 37)), list(range(37, 55)),
                   [55, 56, None] + list(range(72, 87)), [87, 88, None] + list(range(104, 119)), [],
                   [None, None] + list(range(57, 72)), [None, None] + list(range(89, 104))]
        for row, numbers in enumerate(periods):
            for column, number in enumerate(numbers):
                if number is None:
                    continue
                symbol = chemical_symbols[number]
                candidates = [item for item in self.items if item['element'] == symbol and item['kind'] == 'pseudopotential'
                              and (not self.xc.currentData() or item['functional'] == self.xc.currentData())]
                cell = QTableWidgetItem(f'{number}\n{symbol}')
                cell.setData(Qt.ItemDataRole.UserRole, symbol)
                cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                cell.setBackground(QColor('#e6f5ed' if candidates else '#edf0f3'))
                cell.setForeground(QColor('#1c5737' if candidates else '#596371'))
                cell.setToolTip('\n'.join(item['name'] for item in candidates) or '尚未内置经过核对的兼容文件；可自行导入UPF。')
                table.setItem(row, column, cell)

        def select(cell):
            symbol = cell.data(Qt.ItemDataRole.UserRole)
            if symbol:
                self.only_current.setChecked(False)
                self.family.setCurrentIndex(0)
                self.search.setText('element:' + symbol)
                dialog.accept()

        table.itemClicked.connect(select)
        table.itemActivated.connect(select)
        dialog.exec()
