import React from 'react'
import ReactDOM from 'react-dom/client'
import App from './App.jsx'
import * as Tooltip from '@radix-ui/react-tooltip'
import './styles.css'

ReactDOM.createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <Tooltip.Provider delayDuration={0} skipDelayDuration={0}>
      <App />
    </Tooltip.Provider>
  </React.StrictMode>
)
